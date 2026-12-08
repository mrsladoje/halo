"""Watch a set of Hugging Face Jobs and resubmit the ones that infrastructure killed.

    python -m halo_sport.jobs.hf_watch --label corpus=RUN --expect RUN-s0 RUN-s1 ... \
        --retry-cmd "halo_sport/jobs/corpus_hf.sh retry" --status-file DIR/watch_status.json

Every POLL seconds: `hf jobs ps -a --label ... --json`, then `hf jobs inspect` and `hf jobs logs` once per ended
failed job. A job counts as done when COMPLETED. ERROR or CANCELED is a failure:

  INFRA  the status message names a mount, sidecar, scheduling, Hub API, eviction, preemption or node error, or the
         job left no logs, or its logs hold no Python traceback. Resubmitted through the launcher's retry stage, at
         most MAX_RETRIES times per expected job; the retry is named <job>-r1, <job>-r2 (same label).
  CODE   the logs hold a Python traceback. Never retried: the watcher prints the traceback tail and stops.
  TIMEOUT the status message names a timeout. Never retried (a rerun hits the same limit and pays twice).

A job named <job>-r<k> or <job>-retry[-<k>] is an attempt of <job>; the newest attempt is the one that counts.
Exit 0 when every expected job is COMPLETED; otherwise non-zero with the reason (see EXIT_*). No dependencies beyond
the standard library: the hf CLI runs as a subprocess.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import shlex
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field

EXIT_OK = 0
EXIT_CODE_FAILURE = 2
EXIT_RETRIES_EXHAUSTED = 3
EXIT_RETRY_SUBMIT_FAILED = 4
EXIT_CLI_FAILED = 5
EXIT_MISSING = 6
EXIT_NOT_DONE = 7  # --once or --no-retry: jobs still running, or an INFRA failure left unretried
EXIT_TIMEOUT = 8

DONE, FAILED, ACTIVE = "COMPLETED", ("ERROR", "CANCELED"), ("SCHEDULING", "RUNNING")

INFRA_PATTERNS = re.compile(
    r"volume mount|mountvolume|mount failed|sidecar|schedul|hub api error|hub client|\b40[13]\b|\b50[0234]\b"
    r"|evict|preempt|node (failure|lost|not ready|shutdown)|node.{0,20}(failed|unreachable|terminated)"
    r"|imagepull|errimagepull|backoff pulling|insufficient (capacity|resources)|out of capacity"
    r"|unschedulable|connection reset|internal error",
    re.IGNORECASE,
)
TIMEOUT_PATTERN = re.compile(r"time[d ]?out|timeout|deadline exceeded", re.IGNORECASE)
NO_LOGS = re.compile(r"^\s*no logs available", re.IGNORECASE)
ATTEMPT_SUFFIX = re.compile(r"^(?P<base>.+?)(?:-r(?P<r>\d+)|-retry(?:-?(?P<k>\d+))?)$")


class CliError(RuntimeError):
    pass


def run_hf(hf: str, args: list[str], timeout: float = 180.0) -> str:
    try:
        p = subprocess.run([hf, *args], capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as e:
        raise CliError(f"hf {' '.join(args)}: timed out after {timeout:.0f} s") from e
    if p.returncode != 0:
        raise CliError(f"hf {' '.join(args)}: exit {p.returncode}: {(p.stderr or p.stdout).strip()[-500:]}")
    return p.stdout


def list_jobs(hf: str, labels: list[str], namespace: str | None) -> list[dict]:
    args = ["jobs", "ps", "-a", "--limit", "0", "--json"]
    for lab in labels:
        args += ["--label", lab]
    if namespace:
        args += ["--namespace", namespace]
    out = run_hf(hf, args).strip()
    return json.loads(out) if out else []


def inspect_job(hf: str, job_id: str, namespace: str | None) -> dict:
    args = ["jobs", "inspect", job_id, "--json"] + (["--namespace", namespace] if namespace else [])
    d = json.loads(run_hf(hf, args))
    return d[0] if isinstance(d, list) else d


def job_logs(hf: str, job_id: str, namespace: str | None) -> str:
    args = ["jobs", "logs", job_id] + (["--namespace", namespace] if namespace else [])
    try:
        out = run_hf(hf, args)
    except CliError as e:  # a job whose container never started may have no log stream at all
        if "no logs" in str(e).lower():
            return ""
        raise
    return "" if NO_LOGS.match(out) else out


def status_of(job: dict) -> tuple[str, str]:
    """(stage, message) from either `ps` (status is a string) or `inspect` (status is {stage, message})."""
    s = job.get("status")
    if isinstance(s, dict):
        return str(s.get("stage", "")).upper(), str(s.get("message") or "")
    return str(s or "").upper(), str(job.get("status_message") or job.get("message") or "")


def has_traceback(logs: str) -> bool:
    return "Traceback (most recent call last)" in logs


def traceback_tail(logs: str, lines: int = 25) -> str:
    i = logs.rfind("Traceback (most recent call last)")
    return "\n".join((logs[i:] if i >= 0 else logs).rstrip().splitlines()[-lines:])


def classify(message: str, logs: str) -> str:
    """INFRA, CODE or TIMEOUT for an ERROR or CANCELED job."""
    if INFRA_PATTERNS.search(message):
        return "INFRA"
    if TIMEOUT_PATTERN.search(message):
        return "TIMEOUT"
    if has_traceback(logs):
        return "CODE"
    return "INFRA"  # no logs, or logs without a traceback: the job died outside Python


def base_name(name: str, expected: set[str]) -> str | None:
    """The expected job this job is an attempt of, or None."""
    if name in expected:
        return name
    m = ATTEMPT_SUFFIX.match(name)
    while m:
        if m.group("base") in expected:
            return m.group("base")
        m = ATTEMPT_SUFFIX.match(m.group("base"))
    return None


def job_name(job: dict) -> str:
    return job.get("name") or (job.get("labels") or {}).get("name") or ""


@dataclass
class JobState:
    name: str
    state: str = "NEW"  # NEW, MISSING, SCHEDULING, RUNNING, COMPLETED, RETRYING, INFRA, CODE, TIMEOUT, ...
    attempt: str = ""  # the name of the newest attempt
    job_id: str = ""
    attempts: list[str] = field(default_factory=list)
    retries_used: int = 0  # attempts after the first
    reason: str = ""
    missing_polls: int = 0
    pending_retry: str = ""  # a retry submitted by this watcher, not yet listed by `hf jobs ps`
    pending_polls: int = 0
    earlier: dict[str, str] = field(default_factory=dict)  # earlier failed attempt -> its class and message


class Watcher:
    def __init__(self, *, hf, labels, expected, retry_cmd, max_retries=2, namespace=None, since=None,
                 no_retry=False, status_file=None, missing_polls=5, out=sys.stdout):
        self.hf, self.labels, self.namespace = hf, labels, namespace
        self.expected = list(expected)
        self.retry_cmd, self.max_retries, self.no_retry = retry_cmd, max_retries, no_retry
        self.since, self.status_file, self.missing_polls, self.out = since, status_file, missing_polls, out
        self.jobs = {n: JobState(n) for n in self.expected}
        self.classified: dict[str, tuple[str, str, str]] = {}  # job id -> (class, message, traceback tail)
        self.result: tuple[int, str] | None = None

    def log(self, msg: str) -> None:
        print(f"{dt.datetime.now(dt.timezone.utc):%Y-%m-%dT%H:%M:%SZ} {msg}", file=self.out, flush=True)

    def set_state(self, js: JobState, state: str, reason: str = "") -> None:
        if (state, reason) != (js.state, js.reason):
            extra = f" [{js.attempt}]" if js.attempt and js.attempt != js.name else ""
            self.log(f"{js.name}{extra}: {js.state} -> {state}" + (f" ({reason})" if reason else ""))
            js.state, js.reason = state, reason

    def failure_class(self, job: dict) -> tuple[str, str, str]:
        jid = job["id"]
        if jid not in self.classified:
            _, message = status_of(inspect_job(self.hf, jid, self.namespace))
            if INFRA_PATTERNS.search(message):
                logs = ""  # the message is decisive; skip the log fetch
            else:
                logs = job_logs(self.hf, jid, self.namespace)
            cls = classify(message, logs)
            self.classified[jid] = (cls, message, traceback_tail(logs) if cls == "CODE" else "")
        return self.classified[jid]

    def next_retry_name(self, js: JobState, seen: set[str]) -> str:
        k = js.retries_used + 1
        while f"{js.name}-r{k}" in seen:
            k += 1
        return f"{js.name}-r{k}"

    def submit_retry(self, js: JobState, new_name: str) -> bool:
        cmd = shlex.split(self.retry_cmd) + [new_name]
        self.log(f"{js.name}: retry {js.retries_used + 1}/{self.max_retries} -> {new_name}: {shlex.join(cmd)}")
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode != 0:
            self.log(f"{js.name}: retry submit failed (exit {p.returncode}): {(p.stderr or p.stdout).strip()[-800:]}")
            return False
        return True

    def poll(self) -> tuple[int, str] | None:
        """One pass. Returns (exit code, reason) when the watch is over, else None."""
        listed = list_jobs(self.hf, self.labels, self.namespace)
        groups: dict[str, list[dict]] = {n: [] for n in self.expected}
        for j in listed:
            if self.since and str(j.get("created_at", "")) < self.since:
                continue
            b = base_name(job_name(j), set(self.expected))
            if b is not None:
                groups[b].append(j)
        seen = {job_name(j) for j in listed}
        stop: list[tuple[int, str]] = []
        for name in self.expected:
            js, group = self.jobs[name], sorted(groups[name], key=lambda j: str(j.get("created_at", "")))
            js.attempts = [job_name(j) for j in group]
            js.retries_used = max(0, len(group) - 1)
            if js.pending_retry:
                if js.pending_retry in js.attempts:
                    js.pending_retry, js.pending_polls = "", 0
                else:
                    js.pending_polls += 1
                    js.retries_used += 1
                    if js.pending_polls > self.missing_polls:
                        stop.append((EXIT_MISSING, f"{name}: retry {js.pending_retry} never appeared in hf jobs ps"))
                    continue
            if not group:
                js.missing_polls += 1
                self.set_state(js, "MISSING", "no job with this name under the label")
                if js.missing_polls >= self.missing_polls:
                    stop.append((EXIT_MISSING, f"{name}: no job after {js.missing_polls} polls"))
                continue
            js.missing_polls = 0
            for old in group[:-1]:
                o_name, (o_stage, _) = job_name(old), status_of(old)
                if o_stage in FAILED and o_name not in js.earlier:
                    o_cls, o_msg, _ = self.failure_class(old)
                    js.earlier[o_name] = f"{o_stage} {o_cls}: {(o_msg or 'no status message')[:300]}"
                    self.log(f"{name}: earlier attempt {o_name} ({old['id']}) {js.earlier[o_name]}; "
                             f"replaced by {job_name(group[-1])}")
            cur = group[-1]
            js.attempt, js.job_id = job_name(cur), cur["id"]
            stage, _ = status_of(cur)
            if stage == DONE or stage in ACTIVE:
                self.set_state(js, stage)
                continue
            if stage not in FAILED:
                self.set_state(js, stage or "UNKNOWN")
                continue
            cls, message, tb = self.failure_class(cur)
            short = (message or "no status message")[:300]
            if cls == "CODE":
                self.set_state(js, "CODE", f"{stage}: traceback in logs")
                stop.append((EXIT_CODE_FAILURE, f"{js.attempt} ({js.job_id}) failed in code:\n{tb}"))
            elif cls == "TIMEOUT":
                self.set_state(js, "TIMEOUT", f"{stage}: {short}")
                stop.append((EXIT_TIMEOUT, f"{js.attempt} ({js.job_id}) timed out: {short}; not retried"))
            elif js.retries_used >= self.max_retries:
                self.set_state(js, "INFRA", f"{stage}: {short}")
                stop.append((EXIT_RETRIES_EXHAUSTED,
                             f"{name}: {js.retries_used} retries used, last attempt {js.attempt} failed: {short}"))
            elif self.no_retry:
                self.set_state(js, "INFRA", f"{stage}: {short}; --no-retry: would submit "
                                            f"{self.next_retry_name(js, seen)}")
            else:
                self.set_state(js, "INFRA", f"{stage}: {short}")
                new = self.next_retry_name(js, seen)
                if not self.submit_retry(js, new):
                    stop.append((EXIT_RETRY_SUBMIT_FAILED, f"{name}: retry {new} could not be submitted"))
                    continue
                js.pending_retry, js.pending_polls = new, 0
                js.retries_used += 1
                self.set_state(js, "RETRYING", f"submitted {new}")
        self.write_status()
        if stop:
            return min(stop, key=lambda s: (s[0] != EXIT_CODE_FAILURE, s[0]))  # a code failure is the headline
        if all(self.jobs[n].state == DONE for n in self.expected):
            return EXIT_OK, f"all {len(self.expected)} jobs COMPLETED"
        return None

    def summary(self) -> str:
        counts: dict[str, int] = {}
        for js in self.jobs.values():
            counts[js.state] = counts.get(js.state, 0) + 1
        return ", ".join(f"{k} {v}" for k, v in sorted(counts.items()))

    def write_status(self, final: tuple[int, str] | None = None) -> None:
        if not self.status_file:
            return
        d = {"updated_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "labels": self.labels,
             "summary": self.summary(), "jobs": {n: asdict(js) for n, js in self.jobs.items()}}
        if final:
            d["exit_code"], d["exit_reason"] = final
        os.makedirs(os.path.dirname(os.path.abspath(self.status_file)), exist_ok=True)
        tmp = self.status_file + ".tmp"
        with open(tmp, "w") as f:
            json.dump(d, f, indent=1)
        os.replace(tmp, self.status_file)

    def run(self, poll_secs: float = 60.0, once: bool = False, max_cli_errors: int = 10,
            sleep=time.sleep) -> tuple[int, str]:
        errors = 0
        while True:
            try:
                res = self.poll()
                errors = 0
            except (CliError, json.JSONDecodeError, KeyError) as e:
                errors += 1
                self.log(f"hf CLI error {errors}/{max_cli_errors}: {e}")
                res = (EXIT_CLI_FAILED, f"hf CLI failed {errors} times in a row: {e}") if errors >= max_cli_errors \
                    else None
            if res is None and (once or self.no_retry and self._nothing_active()):
                res = (EXIT_NOT_DONE, f"not every job is COMPLETED: {self.summary()}")
            if res is not None:
                self.write_status(res)
                self.log(f"watch ends: exit {res[0]}: {res[1]}")
                return res
            sleep(poll_secs)

    def _nothing_active(self) -> bool:
        """--no-retry: stop once no job can still change state on its own."""
        return not any(js.state in ACTIVE or js.state in ("MISSING", "RETRYING") for js in self.jobs.values())


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hf", default=os.environ.get("HF", "hf"))
    ap.add_argument("--label", action="append", required=True, help="key=value; repeat for several")
    ap.add_argument("--expect", nargs="+", required=True, help="the expected job names")
    ap.add_argument("--retry-cmd", default="", help="launcher retry command; the new job name is appended")
    ap.add_argument("--max-retries", type=int, default=2)
    ap.add_argument("--poll", type=float, default=60.0)
    ap.add_argument("--once", action="store_true", help="one poll, then exit")
    ap.add_argument("--no-retry", action="store_true", help="read only: report, never submit")
    ap.add_argument("--since", default=None, help="ignore jobs created before this ISO time (UTC)")
    ap.add_argument("--namespace", default=None)
    ap.add_argument("--status-file", default=None)
    ap.add_argument("--missing-polls", type=int, default=5)
    a = ap.parse_args(argv)
    if not a.no_retry and not a.retry_cmd:
        ap.error("--retry-cmd is required unless --no-retry")
    w = Watcher(hf=a.hf, labels=a.label, expected=a.expect, retry_cmd=a.retry_cmd, max_retries=a.max_retries,
                namespace=a.namespace, since=a.since, no_retry=a.no_retry, status_file=a.status_file,
                missing_polls=a.missing_polls)
    w.log(f"watching {len(a.expect)} jobs, label {' '.join(a.label)}, poll {a.poll:.0f} s, "
          f"max retries {a.max_retries}{', NO RETRY (read only)' if a.no_retry else ''}")
    code, reason = w.run(poll_secs=a.poll, once=a.once)
    if code:
        print(f"hf_watch: exit {code}: {reason}", file=sys.stderr)
    return code


if __name__ == "__main__":
    sys.exit(main())
