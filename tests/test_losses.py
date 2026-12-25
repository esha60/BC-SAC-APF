"""Objective terms, Eqs. (9)-(17)."""
import math

import pytest
import torch

from wirin import losses as L
from wirin.config import ObjectiveConfig, zeta_schedule


def test_critic_target_eq9_terminal_vs_truncation():
    r = torch.tensor([[1.0], [1.0]])
    d = torch.tensor([[0.0], [1.0]])
    qn = torch.tensor([[10.0], [10.0]])
    lp = torch.tensor([[-2.0], [-2.0]])
    y = L.critic_target(r, d, qn, lp, alpha=0.5, gamma=0.92)
    assert y[0].item() == pytest.approx(1.0 + 0.92 * (10.0 + 1.0))
    assert y[1].item() == pytest.approx(1.0)          # d = 1: no bootstrap


def test_critic_loss_eq10():
    y = torch.zeros(3, 1)
    q1, q2 = torch.ones(3, 1), 2 * torch.ones(3, 1)
    tot, l1, l2 = L.critic_loss(q1, q2, y)
    assert (l1.item(), l2.item(), tot.item()) == (1.0, 4.0, 5.0)


def test_lambda_q_eq14():
    assert L.lambda_q(torch.tensor([[0.1], [-0.2]])).item() == 1.0
    q = torch.tensor([[30.0], [-10.0]], requires_grad=True)
    lam = L.lambda_q(q)
    assert lam.item() == 20.0 and not lam.requires_grad


def test_sac_actor_loss_eq12():
    lp = torch.tensor([[-1.0], [-3.0]])
    q = torch.tensor([[4.0], [8.0]])
    assert L.sac_actor_loss(lp, q, 0.5, torch.tensor(2.0)).item() == pytest.approx(((-0.5 - 4) + (-1.5 - 8)) / 2 / 2)


def test_q_filter_eq15():
    qd = torch.tensor([[1.0], [0.0], [2.0]])
    qp = torch.tensor([[0.0], [1.0], [2.0]])
    assert L.q_filter_mask(qd, qp, 4999, 5000, True).flatten().tolist() == [1, 1, 1]
    assert L.q_filter_mask(qd, qp, 5000, 5000, True).flatten().tolist() == [1, 0, 0]   # strict >
    assert L.q_filter_mask(qd, qp, 9000, 5000, False).flatten().tolist() == [1, 1, 1]


def test_bc_loss_eq13_full_batch_average():
    a_hat = torch.tensor([[0.0, 0.0], [0.0, 0.0]], requires_grad=True)
    a_demo = torch.tensor([[1.0, 1.0], [1.0, 1.0]])
    m = torch.tensor([[1.0], [0.0]])
    l = L.bc_loss(a_hat, a_demo, m)
    assert l.item() == pytest.approx(2.0 / (2 * 2))     # divided by |B| = 2, not by sum(m)
    l.backward()
    assert torch.all(a_hat.grad[1] == 0)


def test_zeta_schedule_eq16():
    o = ObjectiveConfig()
    assert zeta_schedule(0, o) == pytest.approx(0.70)
    assert zeta_schedule(10_000, o) == pytest.approx(0.375)
    assert zeta_schedule(20_000, o) == pytest.approx(0.05)
    assert zeta_schedule(90_000, o) == pytest.approx(0.05)


def test_alpha_loss_eq17_direction():
    la = torch.tensor(math.log(0.7), requires_grad=True)
    # entropy above target (log pi very negative): alpha should decrease -> positive gradient
    L.alpha_loss(la, torch.full((8, 1), -5.0), -2.0).backward()
    assert la.grad.item() > 0
