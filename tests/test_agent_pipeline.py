"""Agent updates (Algorithm 1), ablation modes, checkpoints and the training / evaluation loop
with a fake environment (no CARLA)."""
import csv
import math
import os

import numpy as np
import pytest
import torch

from conftest import rand_obs, small_cfg
from test_buffers_dataset import make_dataset
from wirin.agent import BCSACAPFAgent
from wirin.buffers import DemoBuffer, RolloutBuffer
from wirin.dataset import load_split_arrays, write_split
from wirin.evaluation import evaluate, traffic_seed
from wirin.config import CONDITIONS
from wirin.trainer import Trainer


def filled_buffers(cfg, n=12):
    rb = RolloutBuffer(64, obs_margin=16, seed=0)
    imgs, sts = rand_obs(n + 1)
    rb.start_episode(imgs[0], sts[0])
    for t in range(1, n + 1):
        rb.add(np.random.uniform(-1, 1, 2), 0.1, imgs[t], sts[t], terminal=(t == n))
    di, ds = rand_obs(20, np.random.RandomState(3))
    demo = DemoBuffer(di, ds, np.random.uniform(-1, 1, (20, 2)).astype(np.float32), seed=0)
    return rb, demo


def params(m):
    return [p.detach().clone() for p in m.parameters() if p.requires_grad]


def changed(a, b):
    return any(not torch.equal(x, y) for x, y in zip(a, b))


def test_blended_update_order_and_diagnostics():
    cfg = small_cfg()
    ag = BCSACAPFAgent(cfg)
    rb, demo = filled_buffers(cfg)
    a0, c0, t0 = params(ag.actor), params(ag.critic), [p.clone() for p in ag.critic_target.parameters()]
    info = ag.update(rb, demo)
    for k in ("critic_loss", "critic1_loss", "critic2_loss", "actor_loss", "bc_loss", "sac_loss",
              "zeta", "lambda_q", "alpha", "pass_rate"):
        assert k in info and math.isfinite(info[k]), k
    assert changed(a0, params(ag.actor)) and changed(c0, params(ag.critic))
    # soft update moved the targets by tau toward the online critics
    p, pt_new, pt_old = next(iter(ag.critic.parameters())), next(iter(ag.critic_target.parameters())), t0[0]
    assert torch.allclose(pt_new, 0.995 * pt_old + 0.005 * p.detach(), atol=1e-6)
    assert info["zeta"] == pytest.approx(0.70) and info["pass_rate"] == 1.0   # n < T_q
    assert ag.n_updates == 1
    assert cfg.sac.alpha_min <= ag.alpha <= cfg.sac.alpha_max


def test_critic_does_not_read_demo_buffer():
    cfg = small_cfg()
    ag = BCSACAPFAgent(cfg)
    rb, demo = filled_buffers(cfg)
    calls = []
    orig = demo.sample
    demo.sample = lambda b: calls.append(b) or orig(b)
    ag.update_critics(rb.sample(cfg.sac.batch_size))
    assert calls == []


def test_q_filter_active_after_tq():
    cfg = small_cfg()
    ag = BCSACAPFAgent(cfg)
    rb, demo = filled_buffers(cfg)
    ag.n_updates = cfg.objective.t_q
    _, _, info = ag.actor_losses(rb.sample(4), demo.sample(4))
    assert 0.0 <= info["pass_rate"] <= 1.0
    assert info["zeta"] == pytest.approx(0.70 - 0.65 * 5000 / 20000)


def test_alpha_clamped():
    cfg = small_cfg()
    ag = BCSACAPFAgent(cfg)
    with torch.no_grad():
        ag.log_alpha.fill_(math.log(0.01))
    ag._clamp_alpha()
    assert ag.alpha == pytest.approx(0.05)


@pytest.mark.parametrize("name", ["sac_scratch", "bc_only", "alternating", "no_qfilter", "no_apf"])
def test_ablation_modes_update(name):
    cfg = small_cfg(name)
    ag = BCSACAPFAgent(cfg)
    rb, demo = filled_buffers(cfg)
    if name == "alternating":
        ag.n_updates = cfg.objective.alt_bc_every - 1
    info = ag.update(None if name == "bc_only" else rb, None if name == "sac_scratch" else demo)
    assert math.isfinite(info["actor_loss"])
    if name == "bc_only":
        assert "critic_loss" not in info and info["zeta"] == 1.0 and ag.alpha == pytest.approx(0.7)
    if name == "sac_scratch":
        assert info["zeta"] == 0.0 and "bc_loss" not in info
    if name == "alternating":
        assert "bc_loss" in info
    if name == "no_qfilter":
        ag.n_updates = 10_000
        assert ag.actor_losses(rb.sample(4), demo.sample(4))[2]["pass_rate"] == 1.0


def test_checkpoint_roundtrip(tmp_path):
    cfg = small_cfg()
    ag = BCSACAPFAgent(cfg)
    rb, demo = filled_buffers(cfg)
    ag.update(rb, demo)
    path = str(tmp_path / "c.pt")
    ag.save(path)
    ag2 = BCSACAPFAgent(cfg)
    ag2.load(path)
    img, st = rand_obs(1)
    assert np.allclose(ag.act(img[0], st[0]), ag2.act(img[0], st[0]))
    assert ag2.n_updates == 1 and ag2.alpha == pytest.approx(ag.alpha)
    torch.save({"actor_state": {}}, str(tmp_path / "other.pt"))      # not one of ours
    with pytest.raises(ValueError):
        ag2.load(str(tmp_path / "other.pt"))


# ------------------------------------------------------------------ fake environment
class FakeEnv:
    """Same interface as CarlaDrivingEnv. Collides at step 7 of every third episode,
    otherwise reaches the goal at step 9; tracks every call for the assertions."""

    def __init__(self):
        self.rng = np.random.RandomState(0)
        self.resets, self.filter_flags, self.seeds = [], [], []
        self.episode = -1

    def seed_traffic(self, seed):
        self.seeds.append(seed)

    def _obs(self):
        im, st = rand_obs(1, self.rng)
        return im[0], st[0]

    def reset(self, spawn_index, traffic_seed=None, autopilot=False):
        self.resets.append((spawn_index, traffic_seed, autopilot))
        self.episode += 1
        self.t = 0
        return self._obs()

    def step(self, action=None, apply_filter=False):
        self.filter_flags.append(apply_filter)
        self.t += 1
        collide = self.episode % 3 == 2 and self.t == 7
        goal = self.t >= 9
        terminal, truncated = collide, (not collide) and goal
        outcome = "collision" if collide else ("success" if goal else None)
        info = {"speed": 5.0, "v_lon": 5.0, "e_lat": 0.1, "min_gap": 3.0, "collision": collide,
                "filter_fired": False, "route_fraction": self.t / 9, "R_APF": -0.01, "r_v": 0.2,
                "r_off": 0.0, "executed_action": np.clip(np.asarray(action if action is not None else [0, 0],
                                                                    np.float32), -1, 1), "outcome": outcome}
        return self._obs(), (-40.0 if collide else 0.2), terminal, truncated, info


def tiny_trainer(tmp_path, name="full"):
    data = tmp_path / "demos"
    make_dataset(data, n_ep=10, frames=4)
    write_split(str(data))
    cfg = small_cfg(name)
    cfg.sac.warmup_steps = 5
    cfg.eval.periodic_every = 15
    cfg.eval.n_routes = 2
    env = FakeEnv()
    tr = Trainer(cfg, str(tmp_path / "run"), str(data), env=env, log_every=5)
    return tr, env


def test_training_loop_with_fake_env(tmp_path):
    tr, env = tiny_trainer(tmp_path)
    tr.train(30)
    out = tmp_path / "run"
    assert (out / "final.pt").exists() and (out / "ckpt_step_0000015.pt").exists()
    assert tr.agent.n_updates == 25                        # one update per step after warm-up
    rows = list(csv.DictReader(open(out / "train_episodes.csv")))
    assert {r["outcome"] for r in rows} <= {"success", "collision"}
    ev = list(csv.DictReader(open(out / "periodic_eval.csv")))
    assert len(ev) == 2 and ev[0]["val_expert_mse"] != ""
    # training never used the filter; periodic evaluation always did
    train_resets = [i for i, r in enumerate(env.resets) if r[1] is None]
    assert train_resets and all(r[0] in range(0, 50) for r in env.resets if r[1] is None)
    assert all(r[0] in range(50, 70) for r in env.resets if r[1] is not None)
    # terminal flags: only collisions are terminal, goal truncations are not
    rb = tr.rollout
    term_rewards = rb.rewards[: len(rb)][rb.terminal[: len(rb), 0] == 1]
    assert np.all(term_rewards == -40.0)
    assert np.sum(rb.terminal[: len(rb)]) == np.sum(rb.rewards[: len(rb)] == -40.0)


def test_eval_protocol_seeds_and_filter():
    cfg = small_cfg()
    cfg.eval.n_routes = 3
    env = FakeEnv()
    res = evaluate(env, lambda im, st: np.zeros(2, np.float32), cfg, CONDITIONS["C1"],
                   use_filter=True, seeds_per_route=5)
    assert res["metrics"]["episodes"] == 15
    assert [r[0] for r in env.resets] == [50] * 5 + [51] * 5 + [52] * 5
    assert [r[1] for r in env.resets][:5] == [traffic_seed(0, k) for k in range(5)]
    assert all(env.filter_flags)
    m = res["metrics"]
    assert m["SR"] + m["CR"] + m["LDR"] + m["TOR"] == pytest.approx(100.0)
