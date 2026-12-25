"""BC-SAC-APF agent: one gradient update of Algorithm 1 (lines 10-13) and checkpointing.

Update order (Algorithm 1): critics (Eq. 10) -> soft target update -> zeta (Eq. 16),
lambda_Q (Eq. 14), Q-filter mask (Eq. 15) -> actor (Eq. 11) -> temperature (Eq. 17, clamp).
Critics learn from rollouts only; the actor uses a rollout batch and a demonstration batch.
"""
from __future__ import annotations

import copy
import math
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn

from . import losses as L
from .buffers import DemoBuffer, RolloutBuffer
from .config import Config, zeta_schedule
from .model import Actor, TwinCritic

CHECKPOINT_VERSION = 2


class BCSACAPFAgent:
    def __init__(self, cfg: Config, device: str = "cpu"):
        self.cfg = cfg
        self.device = torch.device(device)
        m, s, o = cfg.model, cfg.sac, cfg.objective
        self.actor = Actor(m).to(self.device)
        self.critic = TwinCritic(m).to(self.device)
        self.critic_target = copy.deepcopy(self.critic)
        for p in self.critic_target.parameters():
            p.requires_grad = False
        self.log_alpha = torch.tensor(math.log(s.alpha0), device=self.device, requires_grad=True)
        self.actor_opt = torch.optim.Adam([p for p in self.actor.parameters() if p.requires_grad], lr=s.actor_lr)
        self.critic_opt = torch.optim.Adam([p for p in self.critic.parameters() if p.requires_grad], lr=s.critic_lr)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=s.alpha_lr)
        self.bc_opt = (torch.optim.Adam([p for p in self.actor.parameters() if p.requires_grad], lr=o.alt_bc_lr)
                       if o.mode == "alternating" else None)
        self.n_updates = 0          # n: actor updates (drives zeta and the Q-filter)
        self.n_critic_updates = 0

    # ------------------------------------------------------------------ helpers
    @property
    def alpha(self) -> float:
        return float(self.log_alpha.exp().item())

    def _clamp_alpha(self) -> None:
        s = self.cfg.sac
        with torch.no_grad():
            self.log_alpha.clamp_(math.log(s.alpha_min), math.log(s.alpha_max))

    def zeta(self) -> float:
        return zeta_schedule(self.n_updates, self.cfg.objective)

    def _step(self, opt, loss, params) -> None:
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(params, self.cfg.sac.grad_clip)
        opt.step()

    # ------------------------------------------------------------------ critic
    def update_critics(self, batch) -> Dict[str, float]:
        img, st, act, rew, nimg, nst, term = batch
        alpha = self.alpha
        with torch.no_grad():
            a2, logp2, _, _ = self.actor.sample(nimg, nst)
            q_next = self.critic_target.q_min(nimg, nst, a2)
            y = L.critic_target(rew, term, q_next, logp2, alpha, self.cfg.sac.gamma)
        q1, q2 = self.critic(img, st, act)
        loss, l1, l2 = L.critic_loss(q1, q2, y)
        self._step(self.critic_opt, loss, self.critic.parameters())
        self.soft_update()
        self.n_critic_updates += 1
        return {"critic_loss": loss.item(), "critic1_loss": l1.item(), "critic2_loss": l2.item(),
                "q_mean": q1.mean().item(), "target_mean": y.mean().item()}

    def soft_update(self) -> None:
        tau = self.cfg.sac.tau
        with torch.no_grad():
            for p, pt in zip(self.critic.parameters(), self.critic_target.parameters()):
                pt.mul_(1.0 - tau).add_(tau * p)
            for b, bt in zip(self.critic.buffers(), self.critic_target.buffers()):
                bt.copy_(b)

    # ------------------------------------------------------------------ actor (blended, Eq. 11)
    def actor_losses(self, rl_batch, demo_batch):
        """Returns (loss, logp of the rollout batch, info). Exposed for unit tests."""
        o = self.cfg.objective
        zeta = self.zeta()
        info: Dict[str, float] = {"zeta": zeta}
        loss = torch.zeros((), device=self.device)
        logp = None
        if zeta < 1.0:
            img, st = rl_batch[0], rl_batch[1]
            a_pi, logp, _, _ = self.actor.sample(img, st)
            q_pi = self.critic.q_min(img, st, a_pi)
            lam = L.lambda_q(q_pi, o.lambda_q_floor)
            l_sac = L.sac_actor_loss(logp, q_pi, self.alpha, lam)
            loss = loss + (1.0 - zeta) * l_sac
            info.update(sac_loss=l_sac.item(), lambda_q=lam.item(), entropy=-logp.mean().item())
        if zeta > 0.0:
            dimg, dst, dact = demo_batch
            a_hat = self.actor.deterministic(dimg, dst)
            with torch.no_grad():
                if o.use_q_filter and self.n_updates >= o.t_q:
                    q_demo = self.critic.q_min(dimg, dst, dact)
                    q_hat = self.critic.q_min(dimg, dst, a_hat.detach())
                else:
                    q_demo = q_hat = torch.zeros(len(dact), 1, device=self.device)
                mask = L.q_filter_mask(q_demo, q_hat, self.n_updates, o.t_q, o.use_q_filter)
            l_bc = L.bc_loss(a_hat, dact, mask)
            loss = loss + zeta * l_bc
            info.update(bc_loss=l_bc.item(), pass_rate=mask.mean().item(),
                        expert_mse_batch=(a_hat.detach() - dact).pow(2).sum(-1).mean().item())
        return loss, logp, info

    def update_actor_and_alpha(self, rl_batch, demo_batch) -> Dict[str, float]:
        loss, logp, info = self.actor_losses(rl_batch, demo_batch)
        self._step(self.actor_opt, loss, self.actor.parameters())
        info["actor_loss"] = loss.item()
        self.n_updates += 1
        if logp is not None and self.cfg.objective.mode != "bc_only":
            la = L.alpha_loss(self.log_alpha, logp, self.cfg.sac.target_entropy)
            self.alpha_opt.zero_grad(set_to_none=True)
            la.backward()
            self.alpha_opt.step()
            self._clamp_alpha()
            info["alpha_loss"] = la.item()
        info["alpha"] = self.alpha
        return info

    # ------------------------------------------------------------------ alternating ablation
    def update_alternating(self, rl_batch, demo: Optional[DemoBuffer]) -> Dict[str, float]:
        """Lu et al. style: plain SAC actor step; every `alt_bc_every` updates a separate
        log-likelihood BC step on the demonstrations with its own optimiser (lr 5e-5)."""
        o = self.cfg.objective
        img, st = rl_batch[0], rl_batch[1]
        a_pi, logp, _, _ = self.actor.sample(img, st)
        q_pi = self.critic.q_min(img, st, a_pi)
        l_sac = (self.alpha * logp - q_pi).mean()
        self._step(self.actor_opt, l_sac, self.actor.parameters())
        la = L.alpha_loss(self.log_alpha, logp, self.cfg.sac.target_entropy)
        self.alpha_opt.zero_grad(set_to_none=True)
        la.backward()
        self.alpha_opt.step()
        self._clamp_alpha()
        self.n_updates += 1
        info = {"actor_loss": l_sac.item(), "sac_loss": l_sac.item(), "alpha": self.alpha,
                "entropy": -logp.mean().item(), "zeta": float("nan")}
        if demo is not None and self.n_updates % o.alt_bc_every == 0:
            dimg, dst, dact = demo.sample(self.cfg.sac.batch_size)
            l_ll = -self.actor.log_prob_of(dimg, dst, dact, o.alt_label_clip).mean()
            self._step(self.bc_opt, l_ll, self.actor.parameters())
            info["bc_loss"] = l_ll.item()
        return info

    # ------------------------------------------------------------------ one gradient update
    def update(self, rollout: Optional[RolloutBuffer], demo: Optional[DemoBuffer]) -> Dict[str, float]:
        mode = self.cfg.objective.mode
        bs = self.cfg.sac.batch_size
        info: Dict[str, float] = {}
        if mode == "bc_only":
            info.update(self.update_actor_and_alpha(None, demo.sample(bs)))
            return info
        rl_batch = rollout.sample(bs)
        info.update(self.update_critics(rl_batch))
        if mode == "alternating":
            info.update(self.update_alternating(rl_batch, demo))
        else:
            demo_batch = demo.sample(bs) if (demo is not None and self.zeta() > 0) else None
            info.update(self.update_actor_and_alpha(rl_batch, demo_batch))
        return info

    # ------------------------------------------------------------------ acting
    @torch.no_grad()
    def act(self, image: np.ndarray, state: np.ndarray, deterministic: bool = True) -> np.ndarray:
        """image (3,112,336) uint8, state (40,) -> action (2,) in [-1, 1]."""
        was_training = self.actor.training
        self.actor.eval()
        img = torch.as_tensor(image[None], device=self.device).float() / 255.0
        st = torch.as_tensor(state[None], device=self.device).float()
        a = self.actor.deterministic(img, st) if deterministic else self.actor.sample(img, st)[0]
        self.actor.train(was_training)
        return a[0].cpu().numpy().astype(np.float32)

    @torch.no_grad()
    def expert_mse(self, images, states, actions, batch: int = 256) -> float:
        """Table 5: mean ||tanh(mu(o)) - a_demo||^2."""
        was_training = self.actor.training
        self.actor.eval()
        tot, n = 0.0, 0
        for i in range(0, len(states), batch):
            img = torch.as_tensor(np.asarray(images[i:i + batch]), device=self.device).float() / 255.0
            st = torch.as_tensor(states[i:i + batch], device=self.device)
            a = torch.as_tensor(actions[i:i + batch], device=self.device)
            tot += (self.actor.deterministic(img, st) - a).pow(2).sum(-1).sum().item()
            n += len(a)
        self.actor.train(was_training)
        return tot / max(n, 1)

    # ------------------------------------------------------------------ checkpoints
    def save(self, path: str, extra: Optional[dict] = None) -> None:
        payload = {"checkpoint_version": CHECKPOINT_VERSION, "config": self.cfg.to_dict(),
                   "config_name": self.cfg.config_name, "seed": self.cfg.seed,
                   "actor": self.actor.state_dict(), "critic": self.critic.state_dict(),
                   "critic_target": self.critic_target.state_dict(),
                   "log_alpha": float(self.log_alpha.item()),
                   "actor_opt": self.actor_opt.state_dict(), "critic_opt": self.critic_opt.state_dict(),
                   "alpha_opt": self.alpha_opt.state_dict(),
                   "bc_opt": self.bc_opt.state_dict() if self.bc_opt else None,
                   "n_updates": self.n_updates, "n_critic_updates": self.n_critic_updates}
        if extra:
            payload.update(extra)
        torch.save(payload, path)

    def load(self, path: str, load_optimizers: bool = True) -> dict:
        ck = torch.load(path, map_location=self.device, weights_only=False)  # own files
        if ck.get("checkpoint_version") != CHECKPOINT_VERSION:
            raise ValueError(f"{path} is not a BC-SAC-APF checkpoint (version {CHECKPOINT_VERSION}) "
                             "written by bc_sac_train.py")
        self.actor.load_state_dict(ck["actor"])
        self.critic.load_state_dict(ck["critic"])
        self.critic_target.load_state_dict(ck["critic_target"])
        with torch.no_grad():
            self.log_alpha.fill_(ck["log_alpha"])
        if load_optimizers:
            self.actor_opt.load_state_dict(ck["actor_opt"])
            self.critic_opt.load_state_dict(ck["critic_opt"])
            self.alpha_opt.load_state_dict(ck["alpha_opt"])
            if self.bc_opt is not None and ck.get("bc_opt"):
                self.bc_opt.load_state_dict(ck["bc_opt"])
        self.n_updates = ck["n_updates"]
        self.n_critic_updates = ck.get("n_critic_updates", 0)
        return ck
