"""Environmental GRPO with ``kscev_decision`` (PRD §6.4 Stage 2): registers the environment in the training process,
then runs Halo's stock script, as ``agent-docs/training-methods/async-grpo/environments/custom.md`` asks.

    torchrun --nproc_per_node=1 halo_sport/jobs/train_env_grpo.py halo_sport/jobs/grpo_env_smoke_<model>.yaml
"""

from halo.entrypoints.script import with_distributed_teardown
from halo_sport.env import register
from scripts.training.grpo.environmental import main

register()

if __name__ == "__main__":
    with_distributed_teardown(main)()
