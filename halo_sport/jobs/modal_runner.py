"""Run one Halo GPU job on Modal: a bash script inside the exact Halo image, then the container stops.

    MODAL=/Users/admin/.venvs/modal/bin/modal
    HALO_IMAGE=train HALO_GPU=H200 HALO_TIMEOUT_MIN=30 \
    HALO_MOUNTS="/abs/local/dir:/remote/dir,..." \
      $MODAL run --detach halo_sport/jobs/modal_runner.py --script job.sh --name smoke --local-out data/modal/smoke

What the container gets (the same layout the HF Jobs launchers use):
  - image   HALO_IMAGE=train -> public.ecr.aws/whitecircle/halo:hopper-1.3.0 (SFT, merge, Gate 2, evals)
            HALO_IMAGE=vllm  -> public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0
            HALO_IMAGE=grpo  -> hopper-1.3.0 with the whole vllm-0.32.0-1.3.0 file system copied to /opt/vr, so one
                                H200:2 container runs Halo's patched vLLM server (GPU 0, from /opt/vr, see
                                modal/grpo.sh) and the Halo trainer (GPU 1). Modal cannot start a function on the vLLM
                                image itself (its `vllm serve` entrypoint takes Modal's startup command).
  - GPU     HALO_GPU, e.g. H200 or H200:2 (one node, NVLink)
  - secret  halo-hf (HF_TOKEN: gated base model pull, adapter push/seal with hub_sync.py)
  - volume  halo-hf-cache at /cache (HF_HOME=/cache/hf): the base model downloads once, not once per job
  - volume  halo-outputs at /outputs: small result files; the script writes them under /outputs/$HALO_RUN
  - mounts  HALO_MOUNTS: local directories, read at container start (code snapshot, inputs); never weights
Hard limits: Modal kills the container at HALO_TIMEOUT_MIN (required, no default), and the function returns as soon
as the script ends, success or failure, so no GPU stays idle. Every job runs under its own run id; the local
entry point downloads /outputs/<run id> to --local-out when the script ends.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import modal

TRAIN_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"

KIND = os.environ.get("HALO_IMAGE", "train")
GPU = os.environ.get("HALO_GPU", "H200")
TIMEOUT_MIN = os.environ.get("HALO_TIMEOUT_MIN")
MOUNTS = [m for m in os.environ.get("HALO_MOUNTS", "").split(",") if m]

if modal.is_local():
    if TIMEOUT_MIN is None:
        sys.exit("set HALO_TIMEOUT_MIN: every Modal GPU job needs a hard timeout")
    if KIND not in ("train", "vllm", "grpo"):
        sys.exit("HALO_IMAGE must be train, vllm or grpo")

if KIND == "grpo":
    image = modal.Image.from_registry(TRAIN_IMAGE).dockerfile_commands([f"COPY --from={VLLM_IMAGE} / /opt/vr/"])
else:
    image = modal.Image.from_registry(TRAIN_IMAGE if KIND == "train" else VLLM_IMAGE)
image = image.env({"HF_HOME": "/cache/hf", "HF_HUB_ENABLE_HF_TRANSFER": "0", "PYTHONUNBUFFERED": "1"})
for m in MOUNTS:
    local, remote = m.split(":", 1)
    if modal.is_local() and not os.path.isdir(local):
        sys.exit(f"mount source {local} is not a directory")
    image = image.add_local_dir(local, remote, copy=False)

app = modal.App("halo")
hf_cache = modal.Volume.from_name("halo-hf-cache", create_if_missing=True)
outputs = modal.Volume.from_name("halo-outputs", create_if_missing=True)


@app.function(
    image=image,
    gpu=GPU,
    timeout=int(float(TIMEOUT_MIN or 10) * 60),
    secrets=[modal.Secret.from_name("halo-hf")],
    volumes={"/cache": hf_cache, "/outputs": outputs},
    cpu=32 if KIND == "grpo" else 16,
    memory=(256 if KIND == "grpo" else 128) * 1024,  # grpo: two 52 GB bf16 loads (server, trainer) plus the merge
    ephemeral_disk=800 * 1024,
)
def run_script(script: str, run_id: str, timeout_min: float) -> int:
    """Run ``script`` with bash; commit both volumes; return its exit code (124: stopped at the soft timeout)."""
    os.makedirs(f"/outputs/{run_id}", exist_ok=True)
    env = dict(os.environ, HALO_RUN=run_id, HALO_OUT=f"/outputs/{run_id}")
    t0 = time.time()
    # The script stops 4 minutes before the hard Modal timeout, so its partial outputs still reach the volume.
    budget = max(60.0, float(timeout_min) * 60 - 240)
    proc = subprocess.Popen(["bash", "-lc", script], env=env, start_new_session=True)
    try:
        rc = proc.wait(timeout=budget)
    except subprocess.TimeoutExpired:
        print(f"HALO_JOB_SOFT_TIMEOUT after {budget:.0f} s: stopping the script, keeping its outputs", flush=True)  # noqa: T201
        os.killpg(proc.pid, 15)
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, 9)
        rc = 124
    with open(f"/outputs/{run_id}/_exit.txt", "w") as f:
        f.write(f"rc={rc} seconds={time.time() - t0:.0f}\n")
    outputs.commit()
    hf_cache.commit()
    print(f"HALO_JOB_END run={run_id} rc={rc} seconds={time.time() - t0:.0f}", flush=True)  # noqa: T201
    return rc


@app.local_entrypoint()
def main(script: str, name: str, local_out: str = ""):
    run_id = f"{name}-{time.strftime('%m%d-%H%M%S')}"
    body = Path(script).read_text()
    print(f"HALO_JOB_START run={run_id} image={KIND} gpu={GPU} timeout={TIMEOUT_MIN} min mounts={MOUNTS}", flush=True)  # noqa: T201
    if os.environ.get("HALO_SPAWN") == "1":
        # Spawn and return: with `modal run --detach` the call keeps running when this local process ends or is
        # killed (Dec 9: three jobs were cancelled together when their local `.remote()` clients died). Progress:
        # `modal app logs <app>`; outputs: `modal volume get halo-outputs /<run id>` once /<run id>/_exit.txt exists.
        call = run_script.spawn(body, run_id, float(TIMEOUT_MIN))
        print(f"HALO_JOB_SPAWNED run={run_id} call={call.object_id}", flush=True)  # noqa: T201
        return
    rc = run_script.remote(body, run_id, float(TIMEOUT_MIN))
    if local_out:
        os.makedirs(local_out, exist_ok=True)
        subprocess.run([sys.executable, "-m", "modal", "volume", "get", "--force", "halo-outputs", f"/{run_id}", local_out],
                       check=False)
        print(f"outputs -> {local_out}/{run_id}", flush=True)  # noqa: T201
    if rc != 0:
        raise SystemExit(f"job {run_id} failed with exit code {rc}")
