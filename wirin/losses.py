"""Objectives of Sections IV-C and IV-D as standalone functions (unit-tested in tests/)."""
from __future__ import annotations

import torch

from .config import ObjectiveConfig, zeta_schedule  # noqa: F401  (re-exported)


def critic_target(r: torch.Tensor, d: torch.Tensor, q_next_min: torch.Tensor,
                  logp_next: torch.Tensor, alpha: float, gamma: float) -> torch.Tensor:
    """Eq. (9): y = r + gamma (1 - d) [Qbar_min(o', a') - alpha log pi(a'|o')]."""
    return r + gamma * (1.0 - d) * (q_next_min - alpha * logp_next)


def critic_loss(q1: torch.Tensor, q2: torch.Tensor, y: torch.Tensor):
    """Eq. (10): sum over both critics of the squared Bellman error (batch mean)."""
    l1 = (q1 - y).pow(2).mean()
    l2 = (q2 - y).pow(2).mean()
    return l1 + l2, l1, l2


def lambda_q(q_min_pi: torch.Tensor, floor: float = 1.0) -> torch.Tensor:
    """Eq. (14): max(1, sg[mean |Q_min(o, a~)|]) over the rollout batch."""
    return torch.clamp(q_min_pi.detach().abs().mean(), min=floor)


def sac_actor_loss(logp: torch.Tensor, q_min_pi: torch.Tensor, alpha: float,
                   lam: torch.Tensor) -> torch.Tensor:
    """Eq. (12): (1/lambda_Q) E[alpha log pi(a~|o) - Q_min(o, a~)]."""
    return (alpha * logp - q_min_pi).mean() / lam


def q_filter_mask(q_demo: torch.Tensor, q_pi: torch.Tensor, n_updates: int,
                  t_q: int, enabled: bool) -> torch.Tensor:
    """Eq. (15): 1 before T_q updates, else 1[Q_min(o, a_demo) - Q_min(o, a_hat) > 0]. No gradient."""
    if not enabled or n_updates < t_q:
        return torch.ones_like(q_demo).detach()
    return (q_demo - q_pi > 0).float().detach()


def bc_loss(a_hat: torch.Tensor, a_demo: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Eq. (13): (1 / 2|B|) sum_j m_j ||a_hat_j - a_demo_j||^2, averaged over the WHOLE batch."""
    per = (a_hat - a_demo).pow(2).sum(-1, keepdim=True)
    return (mask.detach() * per).sum() / (2.0 * a_hat.shape[0])


def blended_actor_loss(l_sac: torch.Tensor, l_bc: torch.Tensor, zeta: float) -> torch.Tensor:
    """Eq. (11)."""
    return (1.0 - zeta) * l_sac + zeta * l_bc


def alpha_loss(log_alpha: torch.Tensor, logp: torch.Tensor, target_entropy: float) -> torch.Tensor:
    """Eq. (17): -E[log alpha (log pi(a~|o) + H_target)]."""
    return -(log_alpha * (logp.detach() + target_entropy)).mean()
