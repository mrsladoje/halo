"""Join two LoRA adapters on the same base into one exact adapter (PRD §6.4, "Adapters").

Per target module, ``ΔW = s₁B₁A₁ + s₂B₂A₂ = [s₁B₁, s₂B₂] · [A₁; A₂]`` with ``sᵢ = alphaᵢ / rᵢ``. The joined adapter has
rank ``r₁ + r₂`` and ``lora_alpha = r₁ + r₂`` (scale 1), so the scales live in ``B``. Both adapters must target the
same modules with one global rank each (no ``rank_pattern`` or ``alpha_pattern``), without rsLoRA or DoRA.

The second adapter must have been trained on the base with the first adapter merged into it, so that
``base + ΔW₁ + ΔW₂`` is the model it learned on.

    python -m halo_sport.join_adapters --first <sft-v5 adapter dir> --second <v5b delta adapter dir> --out <dir>
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping
from pathlib import Path

A, B = ".lora_A.weight", ".lora_B.weight"


def _scale(cfg: Mapping) -> float:
    for k in ("use_rslora", "use_dora"):
        if cfg.get(k):
            raise ValueError(f"{k} adapters are not supported")
    for k in ("rank_pattern", "alpha_pattern"):
        if cfg.get(k):
            raise ValueError(f"{k} is set: per-module ranks are not supported")
    return float(cfg["lora_alpha"]) / float(cfg["r"])


def _modules(sd: Mapping) -> set[str]:
    mods = {k[: -len(A)] for k in sd if k.endswith(A)}
    if mods != {k[: -len(B)] for k in sd if k.endswith(B)}:
        raise ValueError("lora_A and lora_B keys do not pair up")
    extra = [k for k in sd if not (k.endswith(A) or k.endswith(B))]
    if extra:
        raise ValueError(f"keys other than LoRA A/B weights: {extra[:3]}")
    return mods


def join_state(sd1: Mapping, cfg1: Mapping, sd2: Mapping, cfg2: Mapping) -> tuple[dict, dict]:
    """The joined state dict and adapter config of two PEFT LoRA adapters (tensors: torch)."""
    import torch  # noqa: PLC0415

    s1, s2 = _scale(cfg1), _scale(cfg2)
    m1, m2 = _modules(sd1), _modules(sd2)
    if m1 != m2:
        raise ValueError(f"the adapters target different modules: {sorted(m1 ^ m2)[:3]}")
    out = {}
    for m in sorted(m1):
        a1, a2, b1, b2 = sd1[m + A], sd2[m + A], sd1[m + B], sd2[m + B]
        dt = a1.dtype
        out[m + A] = torch.cat([a1.float(), a2.float()], dim=0).to(dt)
        out[m + B] = torch.cat([s1 * b1.float(), s2 * b2.float()], dim=1).to(dt)
    r = int(cfg1["r"]) + int(cfg2["r"])
    cfg = dict(cfg1) | {"r": r, "lora_alpha": r, "rank_pattern": {}, "alpha_pattern": {}}
    return out, cfg


def delta(sd: Mapping, cfg: Mapping, module: str):
    """``ΔW`` of one module (float32), for checks."""
    return _scale(cfg) * (sd[module + B].float() @ sd[module + A].float())


def main(argv: list[str] | None = None) -> None:
    from safetensors.torch import load_file, save_file  # noqa: PLC0415

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--first", type=Path, required=True)
    ap.add_argument("--second", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    cfg1 = json.loads((args.first / "adapter_config.json").read_text())
    cfg2 = json.loads((args.second / "adapter_config.json").read_text())
    sd1 = load_file(str(args.first / "adapter_model.safetensors"))
    sd2 = load_file(str(args.second / "adapter_model.safetensors"))
    sd, cfg = join_state(sd1, cfg1, sd2, cfg2)
    worst = 0.0
    for m in sorted(_modules(sd))[:: max(1, len(sd) // 40)]:
        want = delta(sd1, cfg1, m) + delta(sd2, cfg2, m)
        worst = max(worst, float((delta(sd, cfg, m) - want).abs().max() / (want.abs().max() + 1e-12)))
    if worst > 2e-2:  # bf16 storage of the scaled B
        raise SystemExit(f"joined adapter differs from the sum: worst relative error {worst:.3g}")
    args.out.mkdir(parents=True, exist_ok=True)
    save_file(sd, str(args.out / "adapter_model.safetensors"), metadata={"format": "pt"})
    (args.out / "adapter_config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    print(f"joined {len(_modules(sd))} modules: r {cfg1['r']} + {cfg2['r']} = {cfg['r']}, worst rel. error {worst:.2e}")  # noqa: T201


if __name__ == "__main__":
    main()
