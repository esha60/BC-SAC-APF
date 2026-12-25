import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from wirin.config import make_config  # noqa: E402


def small_cfg(name="full", seed=0, batch=4):
    """Paper configuration with a random-init backbone and a small batch (tests only)."""
    cfg = make_config(name, seed)
    cfg.model.pretrained_backbone = False
    cfg.sac.batch_size = batch
    return cfg


def rand_obs(n, rng=None):
    rng = rng or np.random.RandomState(0)
    return (rng.randint(0, 256, size=(n, 3, 112, 336)).astype(np.uint8),
            rng.randn(n, 40).astype(np.float32))


@pytest.fixture
def cfg():
    return small_cfg()
