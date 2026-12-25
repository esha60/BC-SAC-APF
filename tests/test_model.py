"""Architecture of Sections IV-B/IV-C."""
import numpy as np
import pytest
import torch

from conftest import small_cfg
from wirin.model import Actor, CameraEncoder, ObservationEncoder, StateEncoder, TwinCritic
from wirin.state import STATE_DIM, TOKEN_SLICES


@pytest.fixture(scope="module")
def mcfg():
    return small_cfg().model


def batch(b=2):
    return torch.rand(b, 3, 112, 336), torch.randn(b, STATE_DIM)


def test_tokens_cover_state():
    covered = sorted(i for s in TOKEN_SLICES for i in range(s.start, s.stop))
    assert covered == list(range(40)) and len(TOKEN_SLICES) == 12


def test_encoder_shapes_and_attention(mcfg):
    enc = ObservationEncoder(mcfg)
    img, st = batch(3)
    assert enc.cam(img).shape == (3, 512)
    assert enc.state(st).shape == (3, 128)
    assert enc(img, st).shape == (3, 256)
    beta = enc.cam.last_attention
    assert beta.shape == (3, 3) and torch.allclose(beta.sum(1), torch.ones(3))
    assert enc.fusion[0].in_features == 640


def test_strips_order(mcfg):
    cam = CameraEncoder(mcfg)
    pano = torch.zeros(1, 3, 112, 336)
    pano[..., 112:224] = 1.0
    s = cam.strips(pano)
    assert s.shape == (3, 3, 112, 112)
    assert s[0].max() == 0 and s[1].min() == 1 and s[2].max() == 0


def test_frozen_layers(mcfg):
    cam = CameraEncoder(mcfg)
    assert all(not p.requires_grad for p in cam.frozen.parameters())
    assert all(p.requires_grad for p in cam.trainable.parameters())
    cam.train()
    assert not cam.frozen.training and cam.trainable.training
    names = [type(m).__name__ for m in cam.frozen]
    assert names[:4] == ["Conv2d", "BatchNorm2d", "ReLU", "MaxPool2d"] and len(cam.frozen) == 6


def test_state_transformer_config(mcfg):
    se = StateEncoder(mcfg)
    assert len(se.tf.layers) == 2
    layer = se.tf.layers[0]
    assert layer.self_attn.num_heads == 4 and layer.linear1.out_features == 512
    assert layer.norm_first and layer.dropout.p == 0.1


def test_actor_bounds_and_logprob(mcfg):
    actor = Actor(mcfg).eval()          # dropout off: compare two passes
    img, st = batch(4)
    a, logp, mu, log_std = actor.sample(img, st)
    assert a.shape == (4, 2) and logp.shape == (4, 1)
    assert torch.all(a.abs() <= 1) and torch.all(log_std >= -5) and torch.all(log_std <= 2)
    det = actor.deterministic(img, st)
    assert torch.allclose(det, torch.tanh(mu))
    assert actor.hidden[0].out_features == 256


def test_twin_critic_independent(mcfg):
    tc = TwinCritic(mcfg).eval()
    assert tc.q1.enc is not tc.q2.enc
    ids1 = {id(p) for p in tc.q1.parameters()}
    assert not ids1 & {id(p) for p in tc.q2.parameters()}
    img, st = batch(2)
    q1, q2 = tc(img, st, torch.zeros(2, 2))
    assert q1.shape == (2, 1) and torch.equal(tc.q_min(img, st, torch.zeros(2, 2)), torch.min(q1, q2))
    widths = [m.out_features for m in tc.q1.q if isinstance(m, torch.nn.Linear)]
    assert widths == [256, 256, 1]


def test_actor_and_critics_do_not_share_encoders(mcfg):
    actor, tc = Actor(mcfg), TwinCritic(mcfg)
    assert not {id(p) for p in actor.parameters()} & {id(p) for p in tc.parameters()}
