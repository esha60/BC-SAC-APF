"""Algorithm 1: online BC-SAC-APF training loop, with the ablations of Section V-F.

The environment is injected (`env`), so the loop is tested with a fake environment and run
with `wirin.carla_env.CarlaDrivingEnv` in practice.
"""
from __future__ import annotations

import csv
import json
import math
import os
import time
from collections import defaultdict
from typing import Dict, Optional

import numpy as np

from .agent import BCSACAPFAgent
from .buffers import DemoBuffer, RolloutBuffer
from .config import CONDITIONS, Config
from .dataset import load_split_arrays, load_val_subset
from .evaluation import agent_policy, evaluate
from .seeding import seed_everything

UPDATE_FIELDS = ["step", "n_updates", "actor_loss", "critic_loss", "critic1_loss", "critic2_loss", "bc_loss",
                 "sac_loss", "zeta", "lambda_q", "alpha", "pass_rate", "entropy", "expert_mse_batch", "q_mean"]
EPISODE_FIELDS = ["step", "episode", "spawn_point", "return", "length", "outcome", "collision",
                  "mean_speed", "apf_reward_sum", "r_v_sum", "r_off_sum"]
EVAL_FIELDS = ["step", "n_updates", "SR", "CR", "LDR", "TOR", "RC", "mean_return", "speed",
               "near_miss_pct", "min_gap", "val_expert_mse", "zeta", "alpha"]


class CSVLog:
    def __init__(self, path: str, fields):
        self.path, self.fields = path, fields
        new = not os.path.exists(path)
        self.f = open(path, "a", newline="")
        self.w = csv.DictWriter(self.f, fieldnames=fields, extrasaction="ignore")
        if new:
            self.w.writeheader()

    def write(self, row: Dict) -> None:
        self.w.writerow({k: row.get(k, "") for k in self.fields})
        self.f.flush()

    def close(self) -> None:
        self.f.close()


class Trainer:
    def __init__(self, cfg: Config, out_dir: str, data_root: Optional[str], env=None,
                 device: str = "cpu", log_every: int = 100,
                 periodic_eval: bool = True, eval_env=None):
        self.cfg, self.out, self.env = cfg, out_dir, env
        self.eval_env = eval_env if eval_env is not None else env
        self.device, self.log_every, self.periodic_eval = device, log_every, periodic_eval
        seed_everything(cfg.seed)
        mode = cfg.objective.mode
        needs_demo = mode in ("blended", "bc_only", "alternating")
        self.demo = self.val = None
        if needs_demo:
            if data_root is None:
                raise ValueError(f"configuration {cfg.config_name!r} needs --data (demonstrations)")
            imgs, sts, acts = load_split_arrays(data_root, "train")
            self.demo = DemoBuffer(imgs, sts, acts, device, seed=cfg.seed)
            self.val = load_val_subset(data_root)
        os.makedirs(out_dir, exist_ok=True)          # only once the data is known to be usable
        cfg.save(os.path.join(out_dir, "config.json"))
        self.agent = BCSACAPFAgent(cfg, device)
        self.rollout = (RolloutBuffer(cfg.sac.rollout_capacity, device=device, seed=cfg.seed)
                        if mode != "bc_only" else None)
        self.step = 0
        self.logs = {"updates": CSVLog(os.path.join(out_dir, "train_updates.csv"), UPDATE_FIELDS),
                     "episodes": CSVLog(os.path.join(out_dir, "train_episodes.csv"), EPISODE_FIELDS),
                     "eval": CSVLog(os.path.join(out_dir, "periodic_eval.csv"), EVAL_FIELDS)}

    # ------------------------------------------------------------------ checkpoints / eval
    def checkpoint(self, name: Optional[str] = None) -> str:
        path = os.path.join(self.out, name or f"ckpt_step_{self.step:07d}.pt")
        self.agent.save(path, extra={"step": self.step})
        return path

    def resume(self, path: str) -> None:
        ck = self.agent.load(path)
        self.step = int(ck["step"])

    def periodic(self) -> None:
        row = {"step": self.step, "n_updates": self.agent.n_updates, "zeta": self.agent.zeta(),
               "alpha": self.agent.alpha}
        if self.val is not None:
            row["val_expert_mse"] = self.agent.expert_mse(*self.val)
        if self.periodic_eval and self.eval_env is not None:
            ev = evaluate(self.eval_env, agent_policy(self.agent), self.cfg, CONDITIONS["C1"],
                          use_filter=self.cfg.eval.use_filter, seeds_per_route=self.cfg.eval.periodic_traffic_seeds,
                          episode_log=os.path.join(self.out, "periodic_eval_episodes.csv"),
                          tag={"step": self.step})
            row.update(ev["metrics"])
            if self.eval_env is self.env:      # periodic evaluation changed the traffic: restore it
                self.env.seed_traffic(self.cfg.seed * 1_000_003 + self.step)
        self.logs["eval"].write(row)

    # ------------------------------------------------------------------ main loop
    def train(self, total_steps: Optional[int] = None) -> None:
        T = total_steps or self.cfg.sac.total_env_steps
        if self.cfg.objective.mode == "bc_only":
            return self._train_bc_only(T)
        s, t = self.cfg.sac, self.cfg.task
        lo, hi = t.train_spawn_points
        n_sp = hi - lo + 1
        rng = np.random.RandomState(self.cfg.seed)
        ep = 0
        image, state = self.env.reset(lo + ep % n_sp)
        self.rollout.start_episode(image, state)
        ep_stats = defaultdict(float)
        acc = defaultdict(list)
        t0 = time.time()
        while self.step < T:
            self.step += 1
            if self.step <= s.warmup_steps:
                action = rng.uniform(-1.0, 1.0, size=2).astype(np.float32)
            else:
                action = self.agent.act(image, state, deterministic=False)
            (n_img, n_state), r, terminal, truncated, info = self.env.step(action, apply_filter=False)
            self.rollout.add(info.get("executed_action", action), r, n_img, n_state, terminal)
            ep_stats["return"] += r
            ep_stats["length"] += 1
            ep_stats["speed"] += info.get("speed", 0.0)
            ep_stats["apf"] += info.get("R_APF", 0.0)
            ep_stats["r_v"] += info.get("r_v", 0.0)
            ep_stats["r_off"] += info.get("r_off", 0.0)
            if self.step > s.warmup_steps and len(self.rollout) >= s.batch_size:
                for _ in range(s.updates_per_step):
                    for k, v in self.agent.update(self.rollout, self.demo).items():
                        acc[k].append(v)
            if terminal or truncated:
                self.logs["episodes"].write({
                    "step": self.step, "episode": ep, "spawn_point": lo + ep % n_sp,
                    "return": ep_stats["return"], "length": int(ep_stats["length"]),
                    "outcome": info.get("outcome"), "collision": int(info.get("collision", False)),
                    "mean_speed": ep_stats["speed"] / max(ep_stats["length"], 1),
                    "apf_reward_sum": ep_stats["apf"], "r_v_sum": ep_stats["r_v"], "r_off_sum": ep_stats["r_off"]})
                ep += 1
                ep_stats = defaultdict(float)
                image, state = self.env.reset(lo + ep % n_sp)
                self.rollout.start_episode(image, state)
            else:
                image, state = n_img, n_state
            if self.step % self.log_every == 0 and acc:
                row = {k: float(np.nanmean(v)) for k, v in acc.items()}
                row.update(step=self.step, n_updates=self.agent.n_updates)
                self.logs["updates"].write(row)
                acc = defaultdict(list)
                print(f"[train {self.cfg.config_name} s{self.cfg.seed}] step {self.step} n={self.agent.n_updates} "
                      f"zeta={row.get('zeta', float('nan')):.3f} alpha={row.get('alpha', float('nan')):.3f} "
                      f"pass={row.get('pass_rate', float('nan')):.2f} lamQ={row.get('lambda_q', float('nan')):.2f} "
                      f"({time.time() - t0:.0f}s)", flush=True)
            if self.step % self.cfg.eval.periodic_every == 0:
                self.checkpoint()
                self.periodic()
                if self.periodic_eval and self.eval_env is self.env:
                    # the evaluation drove other routes in this simulator: start a fresh training
                    # episode (the cut one keeps d = 0, so its last target still bootstraps)
                    ep += 1
                    ep_stats = defaultdict(float)
                    image, state = self.env.reset(lo + ep % n_sp)
                    self.rollout.start_episode(image, state)
        self.checkpoint("final.pt")
        for l in self.logs.values():
            l.close()

    def _train_bc_only(self, T: int) -> None:
        """BC-only: zeta = 1, m = 1, same number of actor updates as the online runs (T - warm-up).
        It needs no environment interaction; the environment is used only for the periodic
        evaluations (Section V-F), which are taken at the same step indices."""
        s = self.cfg.sac
        acc = defaultdict(list)
        while self.step < T:
            self.step += 1
            if self.step > s.warmup_steps:
                for k, v in self.agent.update(None, self.demo).items():
                    acc[k].append(v)
            if self.step % self.log_every == 0 and acc:
                row = {k: float(np.nanmean(v)) for k, v in acc.items()}
                row.update(step=self.step, n_updates=self.agent.n_updates)
                self.logs["updates"].write(row)
                acc = defaultdict(list)
            if self.step % self.cfg.eval.periodic_every == 0:
                self.checkpoint()
                self.periodic()
        self.checkpoint("final.pt")
        for l in self.logs.values():
            l.close()
