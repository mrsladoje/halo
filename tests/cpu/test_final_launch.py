"""Final SFT and GRPO phase 1 launch (PRD §6.4 Stages 1 and 2): the configs hold the PRD values, the data split is
disjoint and keeps the 30/50/20 band mix, the Hub upload check fails on any missing or short file, and the launcher's
dry run builds both jobs for both candidates without submitting anything."""

import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

from halo_sport.jobs import hub_sync as hs
from halo_sport.jobs import make_final_data as mf
from tests.cpu.test_gate1d import _row

REPO = Path(__file__).resolve().parents[2]
JOBS = REPO / "halo_sport" / "jobs"
CANDS = ["gemma4", "qwen36"]
BANDS = ["easy", "medium", "hard"]


@pytest.mark.parametrize("cand", CANDS)
def test_sft_config_has_prd_stage1_values(cand):
    yaml = pytest.importorskip("yaml")
    c = yaml.safe_load((JOBS / f"sft_final_{cand}.yaml").read_text())
    assert c["use_peft"] and c["lora_r"] == 16 and c["lora_alpha"] == 32 and c["lora_dropout"] == 0.0
    assert c["lora_target_modules"] == ["q_proj", "k_proj", "v_proj", "o_proj"]
    assert c["packing"] is True and c["max_length"] == 4096
    assert c["per_device_train_batch_size"] == 1 and c["gradient_accumulation_steps"] == 16
    assert c["learning_rate"] == 1.0e-4 and c["lr_scheduler_type"] == "cosine"
    assert c["num_train_epochs"] == 1 and c["seed"] == 42 and c["report_to"] == "none"
    assert c["dataset"] == ["/data/sft.jsonl"]
    assert c["save_strategy"] == "steps" and c["save_steps"] == 200
    assert c["output_dir"].startswith("/tmp/")  # container disk, never the bucket mount
    gate1d = yaml.safe_load((JOBS / f"sft_gate1d_{cand}.yaml").read_text())
    for k in ("model_name_or_path", "attn_implementation", "assistant_message_template", "pad_token"):
        assert c[k] == gate1d[k]


@pytest.mark.parametrize("cand", CANDS)
def test_grpo_config_has_prd_stage2_values(cand):
    yaml = pytest.importorskip("yaml")
    c = yaml.safe_load((JOBS / f"grpo_phase1_{cand}.yaml").read_text())
    assert c["num_generations"] == 16 and c["rollout_temperature"] == 0.8 and c["rollout_top_p"] == 0.95
    assert c["rollout_max_tokens"] == 360 and c["loss_type"] == "dr_grpo" and c["beta"] == 0.02
    assert c["use_peft"] and c["lora_r"] == 64 and c["lora_target_modules"] == ["q_proj", "k_proj", "v_proj", "o_proj"]
    assert c["learning_rate"] == 3.0e-6 and c["lr_scheduler_type"] == "cosine"
    assert c["save_steps"] == 25 and c["environment_type"] == "kscev_decision" and c["rollout_thinking"] is False
    assert c["dataset"] == ["/data/grpo.jsonl"] and c["output_dir"].startswith("/tmp/")
    assert c["model_name_or_path"].startswith("/tmp/")  # the downloaded SFT repo, set again on the command line


def fake_corpus(n_scenes=600, seed=0):
    """Scenes with a mirror (same group) and some counterfactual twins (same pair_id), bands spread by scene."""
    rows = []
    for f in range(n_scenes):
        band = BANDS[[0, 0, 0, 1, 1, 1, 1, 1, 2, 2][(f // 2) % 10]]  # 30/50/20, each band with both kinds
        kind = "trap" if f % 2 else "safe"
        base = _row("J03WMX", f, 3 * f, kind=kind)
        mirror = _row("J03WMX", f, 3 * f + 1, kind=kind, mirrored=True)
        rows += [base | {"band": band}, mirror | {"band": band}]
        if f % 5 == 0:
            pid = f"pair{f}"
            rows[-2] |= {"pair_id": pid, "pair_role": "base"}
            rows.append(_row("J03WMX", f, 3 * f + 2, kind=kind, pair=pid, role="twin") | {"band": BANDS[(f + 1) % 3]})
    return rows


def test_pool_size_and_quota():
    assert mf.pool_size(100) == 800 and mf.pool_size(25) == 200 and mf.pool_size(3, 16, 2) == 24
    q = mf.pool_quota(800)
    band = Counter()
    for (b, _), n in q.items():
        band[b] += n
    assert band == {"easy": 240, "medium": 400, "hard": 160}
    assert all(q[(b, "trap")] - q[(b, "safe")] in (0, 1) for b in BANDS)
    assert sum(mf.pool_quota(37).values()) == 37


def test_split_is_disjoint_and_keeps_the_band_mix():
    rows = fake_corpus()
    pool, sft, facts = mf.split(rows, seed=3, n_pool=200)
    assert len(pool) == 200
    assert Counter(rows[i]["band"] for i in pool) == {"easy": 60, "medium": 100, "hard": 40}
    for b in BANDS:
        kinds = Counter(rows[i]["kind"] for i in pool if rows[i]["band"] == b)
        assert kinds["trap"] == kinds["safe"]
    ids = lambda idx, k: {rows[i][k] for i in idx if rows[i].get(k)}  # noqa: E731
    assert not ids(pool, "id") & ids(sft, "id")
    assert not ids(pool, "group") & ids(sft, "group")
    assert not ids(pool, "pair_id") & ids(sft, "pair_id")
    assert facts["overlap"] == {"decision_ids": 0, "groups": 0, "pairs": 0}
    # a pool scene gives one row; every other row of the corpus is SFT
    assert len(sft) + len(pool) + facts["pool_unit_rows_unused"] == len(rows)
    assert len({rows[i]["group"] for i in pool}) == len(pool)
    # deterministic, and the seed matters
    assert mf.split(rows, seed=3, n_pool=200)[0] == pool
    assert mf.split(rows, seed=4, n_pool=200)[0] != pool


def test_split_refuses_a_short_band():
    rows = [r for r in fake_corpus() if r["band"] != "hard" or r["frame"] % 2]
    with pytest.raises(ValueError, match="hard"):
        mf.split(rows, seed=3, n_pool=1000)


def _write_rows(tmp_path, rows):
    p = tmp_path / "corpus" / "rows.jsonl"
    p.parent.mkdir()
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return p


def test_main_writes_sets_and_manifest(tmp_path):
    rows_path = _write_rows(tmp_path, fake_corpus())
    out = tmp_path / "data"
    mf.main(["--rows", str(rows_path), "--steps", "20", "--seed", "1", "--out", str(out)])
    m = json.loads((out / "final_manifest.json").read_text())
    assert m["pool_size"] == 160 and m["pool_bands"] == {"easy": 48, "medium": 80, "hard": 32}
    assert m["overlap"] == {"decision_ids": 0, "groups": 0, "pairs": 0} and len(m["input_sha256"]) == 64
    grpo = [json.loads(x) for x in (out / "grpo.jsonl").read_text().splitlines()]
    sft = [json.loads(x) for x in (out / "sft.jsonl").read_text().splitlines()]
    assert len(grpo) == 160 and len(sft) == m["sft_rows"]
    assert not {r["id"] for r in grpo} & {r["id"] for r in sft}
    assert {r["band"] for r in grpo} == set(BANDS) and sft[0]["messages"][2]["role"] == "assistant"


def test_main_refuses_held_out_matches(tmp_path):
    from halo_sport import tracking_data as td  # noqa: PLC0415

    rows = fake_corpus(50)
    rows[0] |= {"match": sorted(td.SC_HELD_OUT)[0]}
    with pytest.raises(SystemExit, match="non-calibration"):
        mf.main(["--rows", str(_write_rows(tmp_path, rows)), "--steps", "2", "--out", str(tmp_path / "d")])


class FakeApi:
    """Records uploads into a dict; ``drop`` names files the 'Hub' loses, ``shrink`` files it truncates."""

    def __init__(self, drop=(), shrink=()):
        self.files: dict[str, bytes] = {}
        self.drop, self.shrink = set(drop), set(shrink)

    def create_repo(self, *a, **k):
        pass

    def upload_folder(self, repo_id, folder_path, path_in_repo=None, **k):
        for p in Path(folder_path).rglob("*"):
            if p.is_file():
                rel = (path_in_repo + "/" if path_in_repo else "") + p.relative_to(folder_path).as_posix()
                if rel in self.drop:
                    continue
                data = p.read_bytes()
                self.files[rel] = data[:-1] if rel in self.shrink else data

    def upload_file(self, path_or_fileobj, path_in_repo, repo_id, **k):
        self.files[path_in_repo] = path_or_fileobj
        return SimpleNamespace(oid="abc123")

    def list_repo_tree(self, repo, recursive=True, expand=True, revision=None):
        import hashlib  # noqa: PLC0415

        for path, data in self.files.items():
            lfs = SimpleNamespace(sha256=hashlib.sha256(data).hexdigest()) if len(data) > 10 else None
            yield SimpleNamespace(path=path, size=len(data), blob_id="x", lfs=lfs)


def _model_dir(tmp_path):
    d = tmp_path / "merged"
    (d / "sub").mkdir(parents=True)
    (d / "model-00001-of-00002.safetensors").write_bytes(b"w" * 100)
    (d / "model-00002-of-00002.safetensors").write_bytes(b"v" * 50)
    (d / "config.json").write_text("{}")
    (d / "sub" / "adapter_config.json").write_text('{"r": 16}')
    return d


def test_push_checks_every_file_and_seal_writes_the_marker(tmp_path, monkeypatch):
    d = _model_dir(tmp_path)
    api = FakeApi()
    m = hs.push(api, "ns/repo", d)
    assert m["file_count"] == 4 and m["bytes"] == 100 + 50 + 2 + 9
    hs.push(api, "ns/repo", d / "sub", "sft-adapter")
    monkeypatch.setattr(hs, "read_manifests", lambda api, repo, remote: {
        p: json.loads(api.files[p]) for p in remote if p.startswith(hs.MANIFESTS + "/")})  # fmt: skip
    marker = hs.seal(api, "ns/repo", {"stage": "sft"})
    assert marker["files"] == 5 and marker["parts"]["sft-adapter"]["files"] == 1 and hs.MARKER in api.files


@pytest.mark.parametrize("bad", [{"drop": ["model-00002-of-00002.safetensors"]},
                                 {"shrink": ["model-00001-of-00002.safetensors"]}])  # fmt: skip
def test_push_fails_loudly_on_a_dropped_or_short_file(tmp_path, bad):
    api = FakeApi(**bad)
    with pytest.raises(SystemExit, match="FAILED"):
        hs.push(api, "ns/repo", _model_dir(tmp_path), tries=2)
    assert not any(p.startswith(hs.MANIFESTS) for p in api.files) and hs.MARKER not in api.files


def test_watch_pushes_only_stable_checkpoints(tmp_path):
    out = tmp_path / "grpo"
    (out / "checkpoint-25").mkdir(parents=True)
    (out / "checkpoint-25" / "adapter_model.safetensors").write_bytes(b"a" * 20)
    (out / "checkpoint-50").mkdir()  # no adapter yet: still being written
    seen, done = {}, set()
    assert hs.stable_checkpoints(out, seen, done) == []  # first sight: not yet known to be stable
    assert [p.name for p in hs.stable_checkpoints(out, seen, done)] == ["checkpoint-25"]
    stop = tmp_path / "stop"
    stop.touch()
    api = FakeApi()
    assert hs.watch(api, "ns/g", out, stop, "", poll=0) == 0
    assert "checkpoint-25/adapter_model.safetensors" in api.files


def test_summary_reads_trainer_state(tmp_path):
    p = tmp_path / "trainer_state.json"
    hist = [{"step": s, "loss": 3.0 / s, "learning_rate": 1e-4, "grad_norm": 1.0} for s in range(1, 11)]
    p.write_text(json.dumps({"global_step": 10, "max_steps": 10, "epoch": 1.0,
                             "log_history": hist + [{"step": 10, "train_runtime": 77.0, "train_loss": 1.0}]}))  # fmt: skip
    s = hs.summary(p)
    assert s["global_step"] == 10 and s["first_loss"] == 3.0 and s["last_loss"] == 0.3 and s["s_per_step"] == 7.7


@pytest.fixture
def fake_hf(tmp_path):
    """An `hf` that records its arguments and submits nothing."""
    log = tmp_path / "hf_calls.jsonl"
    hf = tmp_path / "hf"
    hf.write_text(f"#!{sys.executable}\nimport json, sys\nopen({str(log)!r}, 'a').write(json.dumps(sys.argv[1:]) + '\\n')\n"
                  "print('(dry run) Job not submitted.')\n")  # fmt: skip
    hf.chmod(0o755)
    return hf, log


@pytest.mark.parametrize("cand", CANDS)
def test_launcher_dry_run_builds_both_stages(tmp_path, fake_hf, cand):
    hf, log = fake_hf
    rows_path = _write_rows(tmp_path, fake_corpus())
    data = tmp_path / "data"
    env = os.environ | {"HF": str(hf), "PY": sys.executable, "HUBPY": "/usr/bin/false", "DATA": str(data),
                        "ENGINE_COMMIT": "bb2bd1504675", "STEPS": "20", "ROWS": str(rows_path)}  # fmt: skip
    env.pop("SUBMIT", None)
    sh = str(JOBS / "launch_final.sh")
    run = lambda *a: subprocess.run([sh, *a], env=env, cwd=REPO, capture_output=True, text=True)  # noqa: E731
    r = run("data")
    assert r.returncode == 0, r.stderr
    assert json.loads((data / "final_manifest.json").read_text())["pool_size"] == 160
    for stage in ("sft", "grpo"):
        r = run(stage, cand)
        assert r.returncode == 0, r.stdout + r.stderr
        assert "estimate" in r.stdout and "dry run: nothing submitted" in r.stderr
    calls = [json.loads(x) for x in log.read_text().splitlines()]
    assert len(calls) == 3 and all(c[:3] == ["jobs", "run", "--dry-run"] for c in calls)
    sft, server, trainer = (" ".join(c) for c in calls)
    assert f"fin-sft-{cand}" in sft and f"sft_final_{cand}.yaml" in sft
    assert "--dir $R/merged" not in sft and "--meta adapter=sft-adapter" in sft  # adapter only (storage limit)
    assert "hub_sync seal" in sft and "--path-in-repo sft-adapter" in sft
    assert "vllm serve google/" in server or "vllm serve Qwen/" in server  # base; the train-begin sync pushes SFT weights
    assert "merge_peft_adapters.py --adapter_dir $ADAPTER --output_dir $R/sft-merged" in trainer
    assert f"grpo_phase1_{cand}.yaml" in trainer and "--max_steps=20" in trainer
    assert f"snapshot_download as s; m=json.load(open(d('mrsladoje/halo-final-{cand}-sft-bb2bd150'" in trainer
    assert f"hub_sync watch --repo mrsladoje/halo-final-{cand}-grpo1-bb2bd150" in trainer
    group = lambda c: c[c.index("--network-group") + 1]  # noqa: E731
    assert group(calls[1]) == group(calls[2])
    # never the bucket mount for weights: the model is a repo id or the container disk
    assert "/outputs/" not in server and "--model_name_or_path=$R/sft-merged" in trainer
    # the trainer asks the server for the model it serves (a path here is a 404 at the chat-template probe)
    served = server.split("vllm serve ")[1].split()[0]
    assert f"--model_name={served}" in trainer
    # server and trainer render with one template file: the repo's, mounted on both (the image's copy is older)
    assert "jinja-templates:/jinja-templates:ro" in server and "jinja-templates:/workspace/jinja-templates:ro" in trainer
    # the merged dir gets the base tokenizer (the adapter dir has no tokenizer.json), saved after the merge
    assert trainer.index("save_pretrained('$R/sft-merged')") > trainer.index("merge_peft_adapters.py")
    # more steps than the pool was sized for would mean a third pass: refused
    r = subprocess.run([sh, "grpo", cand], env=env | {"STEPS": "21"}, cwd=REPO, capture_output=True, text=True)
    assert r.returncode == 1 and "2 passes" in r.stderr


def test_launcher_rejects_unknown_candidate(tmp_path, fake_hf):
    env = os.environ | {"HF": str(fake_hf[0]), "PY": sys.executable, "DATA": str(tmp_path), "ENGINE_COMMIT": "x" * 8}
    r = subprocess.run([str(JOBS / "launch_final.sh"), "sft", "llama"], env=env, cwd=REPO, capture_output=True, text=True)
    assert r.returncode == 2

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
