"""Phase 4 Step 3: assert in the training container that the GRPO config's max_grad_norm is parsed and honored.

HF Trainer (transformers 5.24.1) clips with args.max_grad_norm before optimizer.step and logs the pre-clip norm. Prints
CLIP_CHECK {...} (parsed optimizer settings and the Trainer source lines that clip); exit 96 when the value is not
parsed or the clip path is absent: the job then stops before any gradient step (Decision Table: STOP, do not patch).

    python -m halo_sport.jobs.clip_check <grpo.yaml>
"""
import inspect
import json
import sys

import yaml
from transformers import HfArgumentParser, Trainer
from trl import GRPOConfig

cfg = sys.argv[1]
src = inspect.getsource(Trainer)
lines = [ln.strip() for ln in src.splitlines() if "clip_grad_norm_" in ln or "max_grad_norm" in ln]
with open(cfg) as fh:
    y = yaml.safe_load(fh)
want = y.get("max_grad_norm")
fields = set(GRPOConfig.__dataclass_fields__)
(a,) = HfArgumentParser((GRPOConfig,)).parse_dict({k: v for k, v in y.items() if k in fields}, allow_extra_keys=True)
d = {k: getattr(a, k) for k in ("max_grad_norm", "adam_beta1", "adam_beta2", "adam_epsilon", "weight_decay", "learning_rate", "warmup_steps")}
d["optim"] = str(a.optim)
d["lr_scheduler_type"] = str(a.lr_scheduler_type)
d["yaml_max_grad_norm"] = want
d["trainer_clip_lines"] = lines[:8]
d["ok"] = bool(want) and abs(a.max_grad_norm - want) < 1e-12 and any("clip_grad_norm_" in ln and "max_grad_norm" in ln for ln in lines)
print("CLIP_CHECK " + json.dumps(d))  # noqa: T201
sys.exit(0 if d["ok"] else 96)
