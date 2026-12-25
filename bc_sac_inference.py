#!/usr/bin/env python3
"""Evaluate trained checkpoints under the protocol of Section V-E (and run a policy live).

Final evaluation of one checkpoint (20 routes x 5 traffic seeds = 100 episodes), filter on:
    python bc_sac_inference.py eval --ckpt runs/full/seed_42/final.pt --condition C1 --filter on
Same checkpoint, filter off (the "deployment filter off" row):
    python bc_sac_inference.py eval --ckpt runs/full/seed_42/final.pt --condition C1 --filter off
Generalisation (no retraining): --condition C2 (WetCloudySunset), C3 (40 vehicles / 30
pedestrians), C4 (Town02, spawn points 0-19).
Autopilot reference (for the normalised return):
    python bc_sac_inference.py eval --autopilot --condition C1 --out eval/autopilot
Expert MSE on the demonstration test split (Table 5):
    python bc_sac_inference.py expert-mse --ckpt runs/full/seed_42/final.pt --data data/demos
Drive one route and show the panorama (needs a display):
    python bc_sac_inference.py live --ckpt runs/full/seed_42/final.pt --route 0
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from wirin.config import CONDITIONS, Config, make_config


def load_agent(ckpt: str, device: str):
    import torch
    from wirin.agent import BCSACAPFAgent
    raw = torch.load(ckpt, map_location="cpu", weights_only=False)
    if "config_name" not in raw:
        raise SystemExit(f"{ckpt} is not a BC-SAC-APF checkpoint written by bc_sac_train.py")
    cfg = make_config(raw["config_name"], raw["seed"])
    cfg.model.pretrained_backbone = False            # weights come from the checkpoint
    agent = BCSACAPFAgent(cfg, device)
    agent.load(ckpt, load_optimizers=False)
    return agent, cfg


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["eval", "expert-mse", "live"])
    p.add_argument("--ckpt")
    p.add_argument("--autopilot", action="store_true", help="evaluate the Traffic Manager expert")
    p.add_argument("--condition", default="C1", choices=sorted(CONDITIONS))
    p.add_argument("--filter", default="on", choices=["on", "off"])
    p.add_argument("--seeds-per-route", type=int, default=None, help="default 5 (Section V-E)")
    p.add_argument("--data", default="data/demos")
    p.add_argument("--out", default=None)
    p.add_argument("--route", type=int, default=0)
    p.add_argument("--device", default=None)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=2000)
    p.add_argument("--tm-port", type=int, default=8000)
    a = p.parse_args()
    import torch
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")

    if a.cmd == "expert-mse":
        from wirin.dataset import load_split_arrays
        agent, _ = load_agent(a.ckpt, device)
        imgs, sts, acts = load_split_arrays(a.data, "test")
        print(json.dumps({"ckpt": a.ckpt, "expert_mse_test": agent.expert_mse(imgs, sts, acts)}))
        return

    if a.autopilot:
        cfg, agent, policy = Config(), None, None
    else:
        agent, cfg = load_agent(a.ckpt, device)
        from wirin.evaluation import agent_policy
        policy = agent_policy(agent, deterministic=cfg.eval.deterministic)
    cfg.sim.host, cfg.sim.port, cfg.sim.tm_port = a.host, a.port, a.tm_port
    cond = CONDITIONS[a.condition]
    from wirin.carla_env import CarlaDrivingEnv
    env = CarlaDrivingEnv(cfg, condition=cond, seed=0)
    try:
        if a.cmd == "live":
            import cv2
            from wirin.evaluation import route_spawn_points, traffic_seed
            image, state = env.reset(route_spawn_points(cond)[a.route], traffic_seed(a.route, 0),
                                     autopilot=policy is None)
            while True:
                if policy is None:
                    (image, state), r, term, trunc, info = env.step()
                else:
                    (image, state), r, term, trunc, info = env.step(policy(image, state),
                                                                    apply_filter=a.filter == "on")
                frame = cv2.cvtColor(np.transpose(image, (1, 2, 0)), cv2.COLOR_RGB2BGR)
                cv2.imshow("panorama (policy input)", cv2.resize(frame, (1008, 336)))
                cv2.waitKey(1)
                if term or trunc:
                    print(info["outcome"])
                    break
            return
        from wirin.evaluation import evaluate
        use_filter = (a.filter == "on") and not a.autopilot
        out = a.out or os.path.join("eval", "autopilot" if a.autopilot else
                                    os.path.relpath(os.path.dirname(a.ckpt), "runs"))
        os.makedirs(out, exist_ok=True)
        tag = {"ckpt": a.ckpt or "autopilot", "config": cfg.config_name if agent else "autopilot",
               "train_seed": cfg.seed if agent else -1}
        name = f"{a.condition}_filter_{'on' if use_filter else 'off'}"
        res = evaluate(env, policy, cfg, cond, use_filter, a.seeds_per_route or cfg.eval.traffic_seeds_per_route,
                       episode_log=os.path.join(out, f"{name}_episodes.csv"), tag=tag)
        with open(os.path.join(out, f"{name}_metrics.json"), "w") as f:
            json.dump({**tag, "condition": a.condition, "filter": use_filter, **res["metrics"]}, f, indent=2)
        print(json.dumps(res["metrics"], indent=2))
    finally:
        env.close()


if __name__ == "__main__":
    main()
