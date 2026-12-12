"""Explicit Hub uploads with a size check, for the final SFT and GRPO jobs (PRD §6.4 Stages 1 and 2).

On Dec 8 the HF bucket volume mount dropped every large file of both Gate 1d SFT jobs (the LoRA adapter, the merged
shards, the end marker) while the jobs ended COMPLETED. So no weight goes through the mount: every weight directory
goes to a private model repo with ``upload_folder``, then the repo is listed and each local file is compared with its
remote copy (present, same size, same SHA-256 where the Hub reports one). Any mismatch exits 1.

    python -m halo_sport.jobs.hub_sync push    --repo NS/NAME --dir DIR [--path-in-repo P]   # upload + check one part
    python -m halo_sport.jobs.hub_sync watch   --repo NS/NAME --dir OUT --stop-file F        # push each checkpoint-*
    python -m halo_sport.jobs.hub_sync seal    --repo NS/NAME                                # check all parts, marker
    python -m halo_sport.jobs.hub_sync verify  --repo NS/NAME [--require-sealed]             # laptop: list and check
    python -m halo_sport.jobs.hub_sync summary --trainer-state F                             # trainer_state to the log

Every push writes ``_manifests/<part>.json`` (local file names, sizes and SHA-256) into the repo. ``seal`` checks every
part against its manifest and only then writes ``_verified.json``: the marker exists only after the check passed.
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import os
import sys
import time
from pathlib import Path

MANIFESTS = "_manifests"
MARKER = "_verified.json"
HASH_CHUNK = 16 << 20


def log(msg: str) -> None:
    sys.stdout.write(f"[hub_sync {time.strftime('%H:%M:%S')}] {msg}\n")
    sys.stdout.flush()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(HASH_CHUNK):
            h.update(chunk)
    return h.hexdigest()


def part_name(path_in_repo: str) -> str:
    return path_in_repo.strip("/").replace("/", "__") or "root"


# HUB_SYNC_SKIP: comma-separated file-name globs left out of every push (for example tokenizer copies in each
# checkpoint), to stay inside the account's private storage limit.
SKIP = [g.strip() for g in os.environ.get("HUB_SYNC_SKIP", "").split(",") if g.strip()]


def skipped(rel: str) -> bool:
    return any(fnmatch.fnmatch(rel.rsplit("/", 1)[-1], g) for g in SKIP)


def local_files(root: Path, hash_files: bool = True) -> dict[str, dict]:
    """``relative path -> {size, sha256}`` for every file under ``root`` (no hidden cache dirs)."""
    out: dict[str, dict] = {}
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root).as_posix()
        if not p.is_file() or rel.startswith(".cache/") or "/.cache/" in rel or skipped(rel):
            continue
        out[rel] = {"size": p.stat().st_size, "sha256": sha256(p) if hash_files else None}
    return out


def remote_files(api, repo: str, revision: str | None = None) -> dict[str, dict]:
    """``path -> {size, sha256}`` for every file of the repo; sha256 is None for small non-LFS files."""
    out: dict[str, dict] = {}
    for item in api.list_repo_tree(repo, recursive=True, expand=True, revision=revision):
        if getattr(item, "size", None) is None or not hasattr(item, "blob_id"):
            continue  # a folder
        lfs = getattr(item, "lfs", None)
        sha = getattr(lfs, "sha256", None) if lfs is not None else None
        out[item.path] = {"size": item.size, "sha256": sha}
    return out


def compare(expected: dict[str, dict], remote: dict[str, dict], prefix: str) -> list[str]:
    """Problems between a part's manifest and the repo listing; empty when every file matches."""
    problems = []
    pre = prefix.strip("/") + "/" if prefix.strip("/") else ""
    for rel, want in sorted(expected.items()):
        got = remote.get(pre + rel)
        if got is None:
            problems.append(f"missing {pre + rel} ({want['size']} bytes)")
        elif got["size"] != want["size"]:
            problems.append(f"size {pre + rel}: local {want['size']} remote {got['size']}")
        elif want.get("sha256") and got.get("sha256") and want["sha256"] != got["sha256"]:
            problems.append(f"sha256 {pre + rel}: local {want['sha256'][:12]} remote {got['sha256'][:12]}")
    return problems


def hub_api():
    from huggingface_hub import HfApi  # noqa: PLC0415

    return HfApi()


def ensure_repo(api, repo: str) -> None:
    api.create_repo(repo, repo_type="model", private=True, exist_ok=True)


def push(api, repo: str, local_dir: Path, path_in_repo: str = "", hash_files: bool = True, tries: int = 3) -> dict:
    """Upload ``local_dir`` to ``repo/path_in_repo``, write its manifest, list the repo and compare. Exit 1 on mismatch."""
    if not local_dir.is_dir():
        raise SystemExit(f"hub_sync push: {local_dir} is not a directory")
    files = local_files(local_dir, hash_files)
    if not files:
        raise SystemExit(f"hub_sync push: {local_dir} holds no files")
    total = sum(f["size"] for f in files.values())
    log(f"push {local_dir} -> {repo}/{path_in_repo or '.'}: {len(files)} files, {total / 1e9:.3f} GB")
    ensure_repo(api, repo)
    part = part_name(path_in_repo)
    manifest = {"part": part, "path_in_repo": path_in_repo.strip("/"), "local_dir": str(local_dir),
                "files": files, "file_count": len(files), "bytes": total,
                "pushed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}  # fmt: skip
    problems: list[str] = []
    for attempt in range(1, tries + 1):
        api.upload_folder(repo_id=repo, folder_path=str(local_dir), path_in_repo=path_in_repo.strip("/") or None,
                          commit_message=f"{part}: {len(files)} files", ignore_patterns=[".cache/**"] + [x for g in SKIP for x in (g, "**/" + g)])  # fmt: skip
        problems = compare(files, remote_files(api, repo), path_in_repo)
        if not problems:
            break
        log(f"attempt {attempt}/{tries}: {len(problems)} mismatches, first: {problems[0]}")
    if problems:
        for p in problems:
            log("MISMATCH " + p)
        raise SystemExit(f"hub_sync push FAILED: {len(problems)} files of {local_dir} differ in {repo}")
    api.upload_file(path_or_fileobj=json.dumps(manifest, indent=1).encode(), path_in_repo=f"{MANIFESTS}/{part}.json",
                    repo_id=repo, commit_message=f"manifest {part}")  # fmt: skip
    log(f"push OK {repo}/{path_in_repo or '.'}: {len(files)} files, {total} bytes match")
    return manifest


def read_manifests(api, repo: str, remote: dict[str, dict]) -> dict[str, dict]:
    from huggingface_hub import hf_hub_download  # noqa: PLC0415

    out = {}
    for path in sorted(p for p in remote if p.startswith(MANIFESTS + "/") and p.endswith(".json")):
        out[path] = json.loads(Path(hf_hub_download(repo, path)).read_text())
    return out


def check_repo(api, repo: str) -> tuple[dict, list[str], dict[str, dict]]:
    remote = remote_files(api, repo)
    manifests = read_manifests(api, repo, remote)
    problems = [] if manifests else [f"{repo} holds no {MANIFESTS}/*.json: nothing was pushed with hub_sync"]
    for m in manifests.values():
        problems += compare(m["files"], remote, m["path_in_repo"])
    return manifests, problems, remote


def seal(api, repo: str, extra: dict | None = None) -> dict:
    """Check every pushed part against the repo listing; write the marker only when all match."""
    manifests, problems, remote = check_repo(api, repo)
    if problems:
        for p in problems:
            log("MISMATCH " + p)
        raise SystemExit(f"hub_sync seal FAILED: {len(problems)} problems in {repo}; no marker written")
    parts = {m["part"]: {"files": m["file_count"], "bytes": m["bytes"]} for m in manifests.values()}
    marker = {"repo": repo, "parts": parts, "files": sum(p["files"] for p in parts.values()),
              "bytes": sum(p["bytes"] for p in parts.values()), "sealed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    marker |= extra or {}
    info = api.upload_file(path_or_fileobj=json.dumps(marker, indent=1).encode(), path_in_repo=MARKER, repo_id=repo,
                           commit_message="verified: every part matches its manifest")  # fmt: skip
    marker["revision"] = getattr(info, "oid", None)
    log("SEALED " + json.dumps(marker))
    return marker


def stable_checkpoints(out_dir: Path, seen: dict[str, tuple], done: set[str]) -> list[Path]:
    """``checkpoint-*`` dirs with an adapter whose file list and sizes did not change since the last poll."""
    ready = []
    for d in sorted(out_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else -1):
        if d.name in done or not (d / "adapter_model.safetensors").exists():
            continue
        snap = tuple((p.relative_to(d).as_posix(), p.stat().st_size, p.stat().st_mtime_ns)
                     for p in sorted(d.rglob("*")) if p.is_file())  # fmt: skip
        if seen.get(d.name) == snap:
            ready.append(d)
        seen[d.name] = snap
    return ready


def watch(api, repo: str, out_dir: Path, stop_file: Path, prefix: str, poll: float) -> int:
    """Push each finished checkpoint while training runs; after the stop file appears, push the rest and return."""
    seen: dict[str, tuple] = {}
    done: set[str] = set()
    failed: set[str] = set()
    log(f"watch {out_dir} -> {repo}/{prefix}, poll {poll:.0f} s, stop on {stop_file}")
    stopping = 0
    while True:
        if stop_file.exists():
            stopping += 1
        for d in stable_checkpoints(out_dir, seen, done):
            try:
                push(api, repo, d, f"{prefix}/{d.name}".strip("/"))
                done.add(d.name)
                failed.discard(d.name)
            except (SystemExit, Exception) as e:  # retried next poll; reported at the end
                failed.add(d.name)
                log(f"push of {d.name} failed, retry next poll: {e}")
        if stopping >= 2:  # two polls after the stop file: every checkpoint had a chance to be stable
            break
        time.sleep(poll)
    log(f"watch end: pushed {sorted(done)}; failed {sorted(failed)}")
    return 1 if failed else 0


def summary(trainer_state: Path) -> dict:
    s = json.loads(trainer_state.read_text())
    hist = s.get("log_history", [])
    train = [h for h in hist if "loss" in h]
    end = next((h for h in reversed(hist) if "train_runtime" in h), {})
    out = {"global_step": s.get("global_step"), "max_steps": s.get("max_steps"), "epoch": s.get("epoch"),
           "first_loss": train[0]["loss"] if train else None, "last_loss": train[-1]["loss"] if train else None,
           "min_loss": min((h["loss"] for h in train), default=None),
           "last_lr": train[-1].get("learning_rate") if train else None,
           "last_grad_norm": train[-1].get("grad_norm") if train else None,
           "train_runtime_s": end.get("train_runtime"), "train_loss": end.get("train_loss"),
           "last_log": hist[-1] if hist else None}  # fmt: skip
    if train and train[-1].get("step") and end.get("train_runtime"):
        out["s_per_step"] = round(float(end["train_runtime"]) / float(train[-1]["step"]), 2)
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("push")
    p.add_argument("--repo", required=True)
    p.add_argument("--dir", type=Path, required=True)
    p.add_argument("--path-in-repo", default="")
    p.add_argument("--no-hash", action="store_true", help="compare sizes only")
    w = sub.add_parser("watch")
    w.add_argument("--repo", required=True)
    w.add_argument("--dir", type=Path, required=True)
    w.add_argument("--stop-file", type=Path, required=True)
    w.add_argument("--prefix", default="checkpoints")
    w.add_argument("--poll", type=float, default=60.0)
    s = sub.add_parser("seal")
    s.add_argument("--repo", required=True)
    s.add_argument("--meta", action="append", default=[], help="KEY=VALUE written into the marker")
    s.add_argument("--out", type=Path, default=None, help="also write the marker here (small file)")
    v = sub.add_parser("verify")
    v.add_argument("--repo", required=True)
    v.add_argument("--require-sealed", action="store_true")
    v.add_argument("--quiet", action="store_true")
    v.add_argument("--expect", nargs="*", default=[], help="glob patterns that must each match a repo file")
    t = sub.add_parser("summary")
    t.add_argument("--trainer-state", type=Path, required=True)
    pre = sub.add_parser("preflight", help="create the private repo; refuse one that is already sealed")
    pre.add_argument("--repo", required=True)
    pre.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)

    if a.cmd == "summary":
        log("TRAINER_STATE_SUMMARY " + json.dumps(summary(a.trainer_state)))
        return
    api = hub_api()
    if a.cmd == "push":
        push(api, a.repo, a.dir, a.path_in_repo, hash_files=not a.no_hash)
    elif a.cmd == "watch":
        raise SystemExit(watch(api, a.repo, a.dir, a.stop_file, a.prefix, a.poll))
    elif a.cmd == "seal":
        marker = seal(api, a.repo, dict(kv.split("=", 1) for kv in a.meta))
        if a.out:
            a.out.parent.mkdir(parents=True, exist_ok=True)
            a.out.write_text(json.dumps(marker, indent=1))
    elif a.cmd == "preflight":
        ensure_repo(api, a.repo)
        if api.file_exists(a.repo, MARKER) and not a.force:
            raise SystemExit(f"{a.repo} is already sealed ({MARKER}); FORCE=1 replaces it")
        log(f"preflight OK: {a.repo} exists, private, not sealed")
    elif a.cmd == "verify":
        if not api.repo_exists(a.repo):
            raise SystemExit(f"verify: {a.repo} does not exist")
        manifests, problems, remote = check_repo(api, a.repo)
        if not a.quiet:
            log(f"{a.repo}: {len(remote)} files, {sum(f['size'] for f in remote.values()) / 1e9:.3f} GB")
            for path, f in sorted(remote.items()):
                sys.stdout.write(f"  {f['size']:>14,d}  {path}\n")
            for m in manifests.values():
                log(f"part {m['part']}: {m['file_count']} files, {m['bytes'] / 1e9:.3f} GB expected")
        sealed = MARKER in remote
        for pat in a.expect:
            hits = [p for p in remote if fnmatch.fnmatchcase(p, pat)]
            log(f"expect {pat}: {len(hits)} files, {sum(remote[p]['size'] for p in hits):,d} bytes")
            if not hits:
                problems.append(f"expected artifact {pat} not in the repo")
        for p in problems:
            log("MISMATCH " + p)
        log(f"verify {a.repo}: {'OK' if not problems else 'FAILED'}, sealed={sealed}")
        if problems or (a.require_sealed and not sealed):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
