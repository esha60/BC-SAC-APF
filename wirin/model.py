"""Networks of Sections IV-B and IV-C.

ObservationEncoder: panorama (3x112x336) + state (40) -> z_obs (256)
    * three 112x112 strips through one ImageNet ResNet-18 (stem, layer1, layer2 frozen),
      global average pooling -> f_k (512)
    * camera attention, Eq. (7): beta_k = softmax_k(eta^T f_k + b_eta), z_img = sum beta_k f_k
    * 12 state tokens, learned position embeddings, 2-layer 4-head pre-norm Transformer
      (FF 512, dropout 0.1), mean pooling -> z_state (128)
    * fusion 640 -> 256 -> 256 with Linear-LayerNorm-ReLU
Actor: z_obs -> 256 -> (mu, log sigma in [-5, 2]); tanh-squashed Gaussian, Eq. (8)
QNetwork: [z_obs; a] -> 256 -> 256 -> 1, each with its own encoder.
"""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

from .config import ModelConfig
from .state import TOKEN_SLICES

_IMNET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_IMNET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def _resnet18(pretrained: bool):
    from torchvision import models
    if not pretrained:
        return models.resnet18(weights=None)
    try:
        from torchvision.models import ResNet18_Weights
        return models.resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    except (ImportError, AttributeError):          # torchvision < 0.13
        return models.resnet18(pretrained=True)


class CameraEncoder(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        bb = _resnet18(cfg.pretrained_backbone)
        self.frozen = nn.Sequential(bb.conv1, bb.bn1, bb.relu, bb.maxpool, bb.layer1, bb.layer2)
        self.trainable = nn.Sequential(bb.layer3, bb.layer4)
        for p in self.frozen.parameters():
            p.requires_grad = False
        self.attn = nn.Linear(cfg.visual_dim, 1)    # eta (512) and b_eta, Eq. (7)
        self.normalize = cfg.imagenet_normalize
        self.register_buffer("mean", _IMNET_MEAN.clone(), persistent=False)
        self.register_buffer("std", _IMNET_STD.clone(), persistent=False)
        self.last_attention = None

    def train(self, mode: bool = True):
        super().train(mode)
        self.frozen.eval()                          # frozen BatchNorm keeps its ImageNet statistics
        return self

    def strips(self, pano: torch.Tensor) -> torch.Tensor:
        """(B, 3, H, 3H) -> (B*3, 3, H, H), camera order L, C, R."""
        b, c, h, w = pano.shape
        s = w // 3
        x = pano[..., : 3 * s].reshape(b, c, h, 3, s).permute(0, 3, 1, 2, 4)
        return x.reshape(b * 3, c, h, s)

    def forward(self, pano: torch.Tensor) -> torch.Tensor:
        """pano: float in [0, 1], (B, 3, 112, 336) -> z_img (B, 512)."""
        b = pano.shape[0]
        x = self.strips(pano)
        if self.normalize:
            x = (x - self.mean) / self.std
        with torch.no_grad():
            x = self.frozen(x)
        x = self.trainable(x)
        f = F.adaptive_avg_pool2d(x, 1).flatten(1).view(b, 3, -1)      # f_k
        beta = torch.softmax(self.attn(f).squeeze(-1), dim=1)          # (B, 3)
        self.last_attention = beta.detach()
        return (beta.unsqueeze(-1) * f).sum(1)


class StateEncoder(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        dims = [s.stop - s.start for s in TOKEN_SLICES]
        assert len(dims) == cfg.n_tokens == 12 and sum(dims) == cfg.state_dim
        d = cfg.state_emb_dim
        self.proj = nn.ModuleList([nn.Linear(k, d) for k in dims])
        self.pos = nn.Parameter(torch.zeros(1, cfg.n_tokens, d))
        nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(d_model=d, nhead=cfg.transformer_heads,
                                           dim_feedforward=cfg.transformer_ff,
                                           dropout=cfg.transformer_dropout,
                                           batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(layer, num_layers=cfg.transformer_layers,
                                        enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        tok = torch.stack([p(s[:, sl]) for p, sl in zip(self.proj, TOKEN_SLICES)], 1) + self.pos
        return self.norm(self.tf(tok)).mean(1)


class ObservationEncoder(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cam = CameraEncoder(cfg)
        self.state = StateEncoder(cfg)
        e = cfg.embed_dim
        self.fusion = nn.Sequential(
            nn.Linear(cfg.visual_dim + cfg.state_emb_dim, e), nn.LayerNorm(e), nn.ReLU(),
            nn.Linear(e, e), nn.LayerNorm(e), nn.ReLU())

    def forward(self, img: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        return self.fusion(torch.cat([self.cam(img), self.state(state)], 1))


class Actor(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.enc = ObservationEncoder(cfg)
        self.hidden = nn.Sequential(nn.Linear(cfg.embed_dim, cfg.actor_hidden), nn.ReLU())
        self.mu = nn.Linear(cfg.actor_hidden, cfg.action_dim)
        self.log_std = nn.Linear(cfg.actor_hidden, cfg.action_dim)

    def dist_params(self, img, state) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.hidden(self.enc(img, state))
        return self.mu(h), self.log_std(h).clamp(self.cfg.log_std_min, self.cfg.log_std_max)

    def log_prob_from_pre_tanh(self, mu, log_std, u) -> torch.Tensor:
        """Eq. (8), summed over the two action dimensions -> (B, 1)."""
        lp = Normal(mu, log_std.exp()).log_prob(u) - torch.log(1 - torch.tanh(u).pow(2) + self.cfg.tanh_eps)
        return lp.sum(-1, keepdim=True)

    def sample(self, img, state):
        """Reparameterised sample: (a, log pi(a|o), mu, log_std)."""
        mu, log_std = self.dist_params(img, state)
        u = Normal(mu, log_std.exp()).rsample()
        return torch.tanh(u), self.log_prob_from_pre_tanh(mu, log_std, u), mu, log_std

    def deterministic(self, img, state) -> torch.Tensor:
        """a_hat = tanh(mu): the deployed action and the BC regression target."""
        mu, _ = self.dist_params(img, state)
        return torch.tanh(mu)

    def log_prob_of(self, img, state, action, clip: float) -> torch.Tensor:
        """log pi(a_demo|o) for the alternating (log-likelihood) ablation; labels clipped."""
        mu, log_std = self.dist_params(img, state)
        u = torch.atanh(action.clamp(-clip, clip))
        return self.log_prob_from_pre_tanh(mu, log_std, u)


class QNetwork(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.enc = ObservationEncoder(cfg)
        h = cfg.critic_hidden
        self.q = nn.Sequential(nn.Linear(cfg.embed_dim + cfg.action_dim, h), nn.ReLU(),
                               nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 1))

    def forward(self, img, state, action) -> torch.Tensor:
        return self.q(torch.cat([self.enc(img, state), action], 1))


class TwinCritic(nn.Module):
    """Q_phi1, Q_phi2: independent networks, each with its own encoder."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.q1 = QNetwork(cfg)
        self.q2 = QNetwork(cfg)

    def forward(self, img, state, action):
        return self.q1(img, state, action), self.q2(img, state, action)

    def q_min(self, img, state, action) -> torch.Tensor:
        q1, q2 = self.forward(img, state, action)
        return torch.min(q1, q2)
