"""Exact unweighted soup of N LoRA adapters trained on the same base (Phase 4 Step 3 soup-full).

Per target module, ``mean ΔW = (1/N) Σ sᵢBᵢAᵢ = [s₁B₁/N, ..., s_NB_N/N] · [A₁; ...; A_N]`` with ``sᵢ = alphaᵢ / rᵢ``.
The soup adapter has rank ``Σ rᵢ`` and ``lora_alpha = Σ rᵢ`` (scale 1), so the scales live in ``B`` (as
``join_adapters``). The check rebuilds every module's ΔW in float64 from the soup and from the inputs and asserts the
relative Frobenius error < 1e-5 (the written dtype is float32, so the error is the float32 rounding only).

    python -m halo_sport.soup_adapters --adapters DIR1 DIR2 DIR3 --out DIR [--report json]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from halo_sport.join_adapters import A, B, _modules, _scale

TOL = 1e-5


def soup_state(sds: list, cfgs: list) -> tuple[dict, dict]:
    import torch  # noqa: PLC0415

    mods = _modules(sds[0])
    for sd, cfg in zip(sds[1:], cfgs[1:], strict=True):
        if _modules(sd) != mods:
            raise ValueError("adapters target different modules")
        if sorted(cfg["target_modules"]) != sorted(cfgs[0]["target_modules"]):
            raise ValueError("target_modules differ")
        if cfg.get("base_model_name_or_path") != cfgs[0].get("base_model_name_or_path"):
            raise ValueError("adapters name different bases")
    n = len(sds)
    out = {}
    for m in sorted(mods):
        out[m + A] = torch.cat([sd[m + A].to(torch.float32) for sd in sds], dim=0).contiguous()
        out[m + B] = torch.cat([sd[m + B].to(torch.float32) * (_scale(c) / n) for sd, c in zip(sds, cfgs, strict=True)],
                               dim=1).contiguous()  # fmt: skip
    r = sum(int(c["r"]) for c in cfgs)
    cfg = dict(cfgs[0]) | {"r": r, "lora_alpha": r}
    return out, cfg


def check(sds: list, cfgs: list, soup: dict, cfg: dict) -> dict:
    import torch  # noqa: PLC0415

    worst, num, den = 0.0, 0.0, 0.0
    n = len(sds)
    for m in sorted(_modules(soup)):
        ref = sum(_scale(c) * (sd[m + B].double() @ sd[m + A].double()) for sd, c in zip(sds, cfgs, strict=True)) / n
        got = _scale(cfg) * (soup[m + B].double() @ soup[m + A].double())
        e = float(torch.linalg.norm(got - ref)) / max(float(torch.linalg.norm(ref)), 1e-30)
        worst = max(worst, e)
        num += float(torch.linalg.norm(got - ref)) ** 2
        den += float(torch.linalg.norm(ref)) ** 2
    return {"modules": len(_modules(soup)), "max_rel_err": worst, "global_rel_err": (num / den) ** 0.5, "tol": TOL,
            "ok": worst < TOL}  # fmt: skip


def main(argv: list[str] | None = None) -> None:
    from safetensors.torch import load_file, save_file  # noqa: PLC0415

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--adapters", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--report", type=Path, default=None)
    a = ap.parse_args(argv)
    sds = [load_file(str(d / "adapter_model.safetensors")) for d in a.adapters]
    cfgs = [json.loads((d / "adapter_config.json").read_text()) for d in a.adapters]
    soup, cfg = soup_state(sds, cfgs)
    rep = check(sds, cfgs, soup, cfg) | {"inputs": [str(d) for d in a.adapters], "rank": cfg["r"]}
    if not rep["ok"]:
        raise SystemExit(f"soup check failed: {rep}")
    a.out.mkdir(parents=True, exist_ok=True)
    save_file(soup, str(a.out / "adapter_model.safetensors"), metadata={"format": "pt"})
    (a.out / "adapter_config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    if a.report:
        a.report.write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps(rep))  # noqa: T201


if __name__ == "__main__":
    main()
