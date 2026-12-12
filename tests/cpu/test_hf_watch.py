"""halo_sport/jobs/hf_watch.py against a fake hf CLI: failure classification, the retry cap, a manual retry counted
as the replacement, and the exit codes."""

import io
import json
import subprocess

import pytest

from halo_sport.jobs import hf_watch as hw

MOUNT_MSG = ("Volume mount failed: MountVolume.SetUp failed for volume \"hf-vol-0\" : sidecar error: Setup failed for "
             "bucket/ns/jobs-artifacts/halo_sport-1abb: Failed to initialize Hub client: Hub API error (401): x")
TRACEBACK = "pip ok\nTraceback (most recent call last):\n  File \"x.py\", line 1\nValueError: bad shard\n"


class FakeHF:
    """Jobs keyed by id; `retry` commands append a new job with the planned outcome for that name."""

    def __init__(self, jobs, retry_outcome=None):
        self.jobs = {j["id"]: j for j in jobs}
        self.retry_outcome = retry_outcome or (lambda name: ("RUNNING", "", ""))
        self.retries = []
        self.t = 100

    def add(self, name, stage, message="", logs=""):
        self.t += 1
        jid = f"id{self.t}"
        self.jobs[jid] = {"id": jid, "name": name, "created_at": f"2026-12-08T06:{self.t:04d}", "status": stage,
                          "_message": message, "_logs": logs, "labels": {"run": "r", "name": name}}
        return jid

    def __call__(self, cmd, capture_output=True, text=True, timeout=None):
        if cmd[0] == "launcher":
            name = cmd[-1]
            self.retries.append(name)
            self.add(name, *self.retry_outcome(name))
            return subprocess.CompletedProcess(cmd, 0, "submitted", "")
        args = cmd[1:]
        if args[:2] == ["jobs", "ps"]:
            ps = [{k: v for k, v in j.items() if not k.startswith("_")} for j in self.jobs.values()]
            return subprocess.CompletedProcess(cmd, 0, json.dumps(ps), "")
        if args[:2] == ["jobs", "inspect"]:
            j = self.jobs[args[2]]
            d = {"id": j["id"], "name": j["name"], "status": {"stage": j["status"], "message": j["_message"]}}
            return subprocess.CompletedProcess(cmd, 0, json.dumps([d]), "")
        if args[:2] == ["jobs", "logs"]:
            logs = self.jobs[args[2]]["_logs"]
            return subprocess.CompletedProcess(cmd, 0, logs or "No logs available\nHint: ...", "")
        raise AssertionError(cmd)


def make(fake, monkeypatch, names, **kw):
    monkeypatch.setattr(hw.subprocess, "run", fake)
    kw.setdefault("retry_cmd", "launcher retry")
    return hw.Watcher(hf="hf", labels=["run=r"], expected=names, out=io.StringIO(), **kw)


@pytest.mark.parametrize("message,logs,want", [
    (MOUNT_MSG, "", "INFRA"),
    (MOUNT_MSG, TRACEBACK, "INFRA"),  # the infrastructure message decides
    ("Pod evicted: node out of memory", "", "INFRA"),
    ("preempted", "", "INFRA"),
    ("", "", "INFRA"),  # no logs at all
    ("Error", "pip install failed\nexit 97\n", "INFRA"),  # logs without a traceback
    ("Error", TRACEBACK, "CODE"),
    ("Job timeout", "", "TIMEOUT"),
])
def test_classify(message, logs, want):
    assert hw.classify(message, logs) == want


def test_attempt_names():
    exp = {"run-s4", "run-s48"}
    assert hw.base_name("run-s48", exp) == "run-s48"
    assert hw.base_name("run-s48-r1", exp) == "run-s48"
    assert hw.base_name("run-s48-retry", exp) == "run-s48"
    assert hw.base_name("run-s48-retry-r1", exp) == "run-s48"
    assert hw.base_name("run-s4-r2", exp) == "run-s4"
    assert hw.base_name("run-s5", exp) is None


def test_all_completed_exits_zero(monkeypatch, tmp_path):
    fake = FakeHF([])
    for n in ("r-s0", "r-s1"):
        fake.add(n, "COMPLETED")
    w = make(fake, monkeypatch, ["r-s0", "r-s1"], status_file=str(tmp_path / "s.json"))
    code, _ = w.run(poll_secs=0, sleep=lambda s: None)
    assert code == hw.EXIT_OK
    st = json.loads((tmp_path / "s.json").read_text())
    assert st["exit_code"] == 0 and st["jobs"]["r-s1"]["state"] == "COMPLETED"


def test_infra_retried_then_completes(monkeypatch):
    fake = FakeHF([], retry_outcome=lambda name: ("COMPLETED", "", ""))
    fake.add("r-s0", "COMPLETED")
    fake.add("r-s1", "ERROR", MOUNT_MSG)
    w = make(fake, monkeypatch, ["r-s0", "r-s1"])
    code, _ = w.run(poll_secs=0, sleep=lambda s: None)
    assert code == hw.EXIT_OK
    assert fake.retries == ["r-s1-r1"]


def test_retry_cap(monkeypatch):
    fake = FakeHF([], retry_outcome=lambda name: ("ERROR", MOUNT_MSG, ""))
    fake.add("r-s0", "ERROR", MOUNT_MSG)
    w = make(fake, monkeypatch, ["r-s0"])
    code, reason = w.run(poll_secs=0, sleep=lambda s: None)
    assert code == hw.EXIT_RETRIES_EXHAUSTED
    assert fake.retries == ["r-s0-r1", "r-s0-r2"]  # never a third
    assert "2 retries used" in reason


def test_code_failure_never_retried(monkeypatch):
    fake = FakeHF([])
    fake.add("r-s0", "RUNNING")
    fake.add("r-s1", "ERROR", "Error", TRACEBACK)
    w = make(fake, monkeypatch, ["r-s0", "r-s1"])
    code, reason = w.run(poll_secs=0, sleep=lambda s: None)
    assert code == hw.EXIT_CODE_FAILURE
    assert fake.retries == []
    assert "ValueError: bad shard" in reason


def test_canceled_without_logs_is_infra(monkeypatch):
    fake = FakeHF([], retry_outcome=lambda name: ("COMPLETED", "", ""))
    fake.add("r-s0", "CANCELED")
    w = make(fake, monkeypatch, ["r-s0"])
    assert w.run(poll_secs=0, sleep=lambda s: None)[0] == hw.EXIT_OK
    assert fake.retries == ["r-s0-r1"]


def test_timeout_not_retried(monkeypatch):
    fake = FakeHF([])
    fake.add("r-s0", "ERROR", "Job timeout after 4h")
    w = make(fake, monkeypatch, ["r-s0"])
    assert w.run(poll_secs=0, sleep=lambda s: None)[0] == hw.EXIT_TIMEOUT
    assert fake.retries == []


def test_manual_retry_counts_as_replacement(monkeypatch):
    """The live corpus-062892d3 case: s48 ERROR (mount), a hand-made s48-retry RUNNING. No new submit."""
    fake = FakeHF([])
    fake.add("r-s0", "COMPLETED")
    fake.add("r-s48", "ERROR", MOUNT_MSG)
    fake.add("r-s48-retry", "RUNNING")
    w = make(fake, monkeypatch, ["r-s0", "r-s48"], no_retry=True)
    code, _ = w.run(poll_secs=0, once=True, sleep=lambda s: None)
    assert code == hw.EXIT_NOT_DONE
    assert fake.retries == []
    js = w.jobs["r-s48"]
    assert js.state == "RUNNING" and js.attempt == "r-s48-retry" and js.retries_used == 1
    assert js.earlier["r-s48"].startswith("ERROR INFRA")


def test_manual_retry_uses_up_one_of_the_cap(monkeypatch):
    fake = FakeHF([], retry_outcome=lambda name: ("ERROR", MOUNT_MSG, ""))
    fake.add("r-s0", "ERROR", MOUNT_MSG)
    fake.add("r-s0-retry", "ERROR", MOUNT_MSG)
    w = make(fake, monkeypatch, ["r-s0"])
    assert w.run(poll_secs=0, sleep=lambda s: None)[0] == hw.EXIT_RETRIES_EXHAUSTED
    assert fake.retries == ["r-s0-r2"]


def test_no_retry_reports_but_submits_nothing(monkeypatch):
    fake = FakeHF([])
    fake.add("r-s0", "ERROR", MOUNT_MSG)
    w = make(fake, monkeypatch, ["r-s0"], no_retry=True)
    code, _ = w.run(poll_secs=0, sleep=lambda s: None)
    assert code == hw.EXIT_NOT_DONE and fake.retries == []
    assert "would submit r-s0-r1" in w.jobs["r-s0"].reason


def test_retry_submit_failure(monkeypatch):
    fake = FakeHF([])
    fake.add("r-s0", "ERROR", MOUNT_MSG)

    def run(cmd, **kw):
        if cmd[0] == "launcher":
            return subprocess.CompletedProcess(cmd, 1, "", "refused")
        return fake(cmd, **kw)

    w = make(fake, monkeypatch, ["r-s0"])
    monkeypatch.setattr(hw.subprocess, "run", run)
    assert w.run(poll_secs=0, sleep=lambda s: None)[0] == hw.EXIT_RETRY_SUBMIT_FAILED


def test_missing_job_exits(monkeypatch):
    fake = FakeHF([])
    fake.add("r-s0", "COMPLETED")
    w = make(fake, monkeypatch, ["r-s0", "r-s1"], missing_polls=3)
    assert w.run(poll_secs=0, sleep=lambda s: None)[0] == hw.EXIT_MISSING


def test_cli_failure_exits(monkeypatch):
    def run(cmd, **kw):
        return subprocess.CompletedProcess(cmd, 1, "", "401 Unauthorized")

    w = make(FakeHF([]), monkeypatch, ["r-s0"])
    monkeypatch.setattr(hw.subprocess, "run", run)
    assert w.run(poll_secs=0, max_cli_errors=3, sleep=lambda s: None)[0] == hw.EXIT_CLI_FAILED


def test_since_ignores_old_jobs(monkeypatch):
    fake = FakeHF([])
    fake.add("r-s0", "ERROR", "Error", TRACEBACK)  # an older run's job with the same name
    fake.add("r-s0", "COMPLETED")
    fake.jobs["id101"]["created_at"] = "2026-12-01T00:00"
    w = make(fake, monkeypatch, ["r-s0"], since="2026-12-08")
    assert w.run(poll_secs=0, sleep=lambda s: None)[0] == hw.EXIT_OK

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
