"""Replay buffers: D_demo (fixed, actor BC term only) and D_rollout (online, FIFO 50,000).

The rollout buffer stores each observation once. A transition refers to the ids of its
observation o and next observation o'; consecutive steps share an observation, so the
memory is ~1 panorama per transition instead of 2. Observations are kept in a ring that is
larger than the transition ring by `obs_margin`; a transition is only sampled while both of
its observations are still held.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import torch


class RolloutBuffer:
    def __init__(self, capacity: int = 50_000, obs_margin: Optional[int] = None,
                 img_shape=(3, 112, 336), state_dim: int = 40, action_dim: int = 2,
                 device: str = "cpu", seed: Optional[int] = None):
        self.cap = int(capacity)
        self.obs_cap = int(capacity + (obs_margin if obs_margin is not None else max(1000, capacity // 10)))
        self.device = device
        self.images = np.zeros((self.obs_cap, *img_shape), np.uint8)
        self.states = np.zeros((self.obs_cap, state_dim), np.float32)
        self.n_obs = 0                       # global observation counter
        self.obs_id = np.zeros(self.cap, np.int64)
        self.next_obs_id = np.zeros(self.cap, np.int64)
        self.actions = np.zeros((self.cap, action_dim), np.float32)
        self.rewards = np.zeros((self.cap, 1), np.float32)
        self.terminal = np.zeros((self.cap, 1), np.float32)     # d: collision / lane departure only
        self.ptr = 0
        self.size = 0
        self._last_obs_id = None
        self.rng = np.random.RandomState(seed)

    # -- observations
    def add_obs(self, image: np.ndarray, state: np.ndarray) -> int:
        oid = self.n_obs
        self.images[oid % self.obs_cap] = image
        self.states[oid % self.obs_cap] = state
        self.n_obs += 1
        return oid

    def start_episode(self, image, state) -> None:
        self._last_obs_id = self.add_obs(image, state)

    def add(self, action, reward: float, next_image, next_state, terminal: bool) -> None:
        """Store (o, a, r, o', d); o is the observation of the previous call / start_episode."""
        assert self._last_obs_id is not None, "call start_episode() after every reset"
        nid = self.add_obs(next_image, next_state)
        self.obs_id[self.ptr] = self._last_obs_id
        self.next_obs_id[self.ptr] = nid
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.terminal[self.ptr] = float(terminal)
        self._last_obs_id = nid
        self.ptr = (self.ptr + 1) % self.cap
        self.size = min(self.size + 1, self.cap)

    def _valid(self, idx: np.ndarray) -> np.ndarray:
        oldest = self.n_obs - self.obs_cap
        return (self.obs_id[idx] >= oldest) & (self.next_obs_id[idx] >= oldest)

    def sample(self, batch: int):
        idx = self.rng.randint(0, self.size, size=batch)
        bad = ~self._valid(idx)
        while bad.any():
            idx[bad] = self.rng.randint(0, self.size, size=int(bad.sum()))
            bad = ~self._valid(idx)
        o = self.obs_id[idx] % self.obs_cap
        o2 = self.next_obs_id[idx] % self.obs_cap
        t = lambda a: torch.as_tensor(a, device=self.device)
        return (t(self.images[o]).float() / 255.0, t(self.states[o]), t(self.actions[idx]),
                t(self.rewards[idx]), t(self.images[o2]).float() / 255.0, t(self.states[o2]),
                t(self.terminal[idx]))

    def __len__(self) -> int:
        return self.size


class DemoBuffer:
    """Fixed demonstration buffer (training split). Read only by the BC term of the actor."""

    def __init__(self, images, states, actions, device: str = "cpu", seed: Optional[int] = None):
        assert len(images) == len(states) == len(actions)
        self.images, self.states, self.actions = images, states, actions
        self.device = device
        self.rng = np.random.RandomState(seed)

    def sample(self, batch: int):
        idx = np.sort(self.rng.randint(0, len(self.states), size=batch))   # sorted: faster on memmap
        t = lambda a: torch.as_tensor(np.asarray(a), device=self.device)
        return t(self.images[idx]).float() / 255.0, t(self.states[idx]), t(self.actions[idx])

    def __len__(self) -> int:
        return len(self.states)
