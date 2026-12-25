"""Rollout buffer (shared observations, terminal flag), demo dataset and episode-level split."""
import json
import os

import numpy as np
import pytest

from conftest import rand_obs
from wirin.buffers import DemoBuffer, RolloutBuffer
from wirin.dataset import (EpisodeWriter, load_split_arrays, load_val_subset, make_split,
                           write_split)


def test_rollout_links_next_obs_and_terminal():
    buf = RolloutBuffer(capacity=10, obs_margin=4, seed=0)
    imgs, sts = rand_obs(8)
    buf.start_episode(imgs[0], sts[0])
    buf.add([0.1, 0.2], 1.0, imgs[1], sts[1], terminal=False)
    buf.add([0.3, 0.4], -40.0, imgs[2], sts[2], terminal=True)
    buf.start_episode(imgs[3], sts[3])                         # after reset: new o
    buf.add([0.5, 0.6], 0.5, imgs[4], sts[4], terminal=False)
    assert len(buf) == 3
    for k, (o, o2) in enumerate([(0, 1), (1, 2), (3, 4)]):
        assert np.array_equal(buf.states[buf.obs_id[k] % buf.obs_cap], sts[o])
        assert np.array_equal(buf.states[buf.next_obs_id[k] % buf.obs_cap], sts[o2])
    assert buf.terminal[:3, 0].tolist() == [0, 1, 0]
    b = buf.sample(16)
    assert b[0].shape == (16, 3, 112, 336) and float(b[0].max()) <= 1.0
    assert b[6].shape == (16, 1)


def test_rollout_fifo_and_validity():
    buf = RolloutBuffer(capacity=5, obs_margin=2, seed=0)
    imgs, sts = rand_obs(30)
    buf.start_episode(imgs[0], sts[0])
    for t in range(1, 30):
        buf.add([0, 0], float(t), imgs[t], sts[t], False)
    assert len(buf) == 5
    assert sorted(buf.rewards[:, 0].tolist()) == [25, 26, 27, 28, 29]   # oldest dropped
    for _ in range(20):
        _, st, _, r, _, st2, _ = buf.sample(5)
        for i in range(5):
            t = int(r[i, 0])
            assert np.allclose(st[i].numpy(), sts[t - 1]) and np.allclose(st2[i].numpy(), sts[t])


def make_dataset(root, n_ep=20, frames=5):
    w = EpisodeWriter(str(root))
    rng = np.random.RandomState(1)
    for e in range(n_ep):
        im, st = rand_obs(frames, rng)
        st[:, 0] = e                                        # tag frames with their episode
        w.write_episode(im, st, rng.uniform(-1, 1, (frames, 2)).astype(np.float32), spawn_point=e % 50)
    return w


def test_split_episode_level_and_reproducible(tmp_path):
    make_dataset(tmp_path)
    s = write_split(str(tmp_path), val_subset=30)
    ids = s["train"] + s["val"] + s["test"]
    assert sorted(ids) == list(range(20)) and len(set(ids)) == 20
    assert s["frames"]["train"] == 70 and s["frames"]["val"] == 15 and s["frames"]["test"] == 15
    again = make_split(json.load(open(tmp_path / "index.json"))["episodes"], seed=0)
    assert again["train"] == s["train"]
    assert write_split(str(tmp_path))["train"] == s["train"]   # not redrawn
    tr = load_split_arrays(str(tmp_path), "train")[1]
    te = load_split_arrays(str(tmp_path), "test")[1]
    assert not set(tr[:, 0].tolist()) & set(te[:, 0].tolist())  # no episode in two splits
    vi, vs, va = load_val_subset(str(tmp_path))
    assert len(vs) == 15 and vi.shape[1:] == (3, 112, 336)


def test_demo_buffer(tmp_path):
    make_dataset(tmp_path)
    write_split(str(tmp_path))
    d = DemoBuffer(*load_split_arrays(str(tmp_path), "train"), seed=0)
    img, st, act = d.sample(8)
    assert img.shape == (8, 3, 112, 336) and st.shape == (8, 40) and act.shape == (8, 2)
