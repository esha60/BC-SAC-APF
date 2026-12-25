#!/usr/bin/env python3
"""Train BC-SAC-APF or one of its ablations (Algorithm 1, Sections IV-D and V-D/F).

    python bc_sac_train.py --data data/demos --config full --seed 42 --out runs
    python bc_sac_train.py --data data/demos --config sac_scratch --seed 123 --out runs

Configurations: full (default), no_qfilter, no_apf, sac_scratch, bc_only, alternating.
`full_no_filter` trains exactly like `full`; it only switches the deployment filter off at
evaluation, so evaluate the `full` checkpoints with --filter off instead of retraining.

Outputs in <out>/<config>/seed_<seed>/: config.json, ckpt_step_*.pt (every 5,000 steps),
final.pt, train_updates.csv, train_episodes.csv, periodic_eval.csv, periodic_eval_episodes.csv.
"""
from __future__ import annotations

import argparse
import os
import sys

from wirin.config import ABLATIONS, make_config


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="full", choices=sorted(ABLATIONS))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data", default="data/demos", help="dataset root with split.json")
    p.add_argument("--out", default="runs")
    p.add_argument("--steps", type=int, default=None, help="override the 100,000-step budget (debug only)")
    p.add_argument("--resume", default=None, help="checkpoint to resume from (rollout buffer restarts empty)")
    p.add_argument("--device", default=None)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=2000)
    p.add_argument("--tm-port", type=int, default=8000)
    p.add_argument("--no-periodic-eval", action="store_true", help="skip the 20-route evaluation every 5,000 steps")
    a = p.parse_args()

    if a.config == "full_no_filter":
        sys.exit("full_no_filter needs no training: evaluate the 'full' checkpoints with --filter off")
    cfg = make_config(a.config, a.seed)
    cfg.sim.host, cfg.sim.port, cfg.sim.tm_port = a.host, a.port, a.tm_port
    import torch
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    out = os.path.join(a.out, a.config, f"seed_{a.seed}")

    from wirin.trainer import Trainer
    # data first (fails fast without a simulator), then the environment
    trainer = Trainer(cfg, out, a.data, env=None, device=device,
                      periodic_eval=not a.no_periodic_eval)
    from wirin.carla_env import CarlaDrivingEnv
    env = CarlaDrivingEnv(cfg, seed=a.seed)
    trainer.env = trainer.eval_env = env
    if a.resume:
        trainer.resume(a.resume)
    try:
        trainer.train(a.steps)
    finally:
        env.close()


if __name__ == "__main__":
    main()
