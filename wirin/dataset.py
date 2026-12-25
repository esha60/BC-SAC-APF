"""Demonstration dataset (Sections IV-A and V-C).

Layout on disk
--------------
<root>/episodes/ep_000000.npz   images (T,3,112,336) uint8, states (T,40) f32, actions (T,2) f32
<root>/index.json               one entry per episode (id, file, frames, spawn point, outcome, ...)
<root>/split.json               episode-level 70/15/15 split drawn once with seed 0,
                                plus the fixed 2,000-frame validation subset
<root>/packed/<split>_*.npy     contiguous arrays per split, memory-mapped by training

Every script reads split.json, so all seeds and all evaluations use the same partition.
"""
from __future__ import annotations

import json
import os
import random
from typing import Dict, List, Optional, Sequence

import numpy as np

FORMAT_VERSION = 2


class EpisodeWriter:
    def __init__(self, root: str, meta: Optional[dict] = None):
        self.root = root
        os.makedirs(os.path.join(root, "episodes"), exist_ok=True)
        self.index_path = os.path.join(root, "index.json")
        if os.path.exists(self.index_path):
            with open(self.index_path) as f:
                self.index = json.load(f)
        else:
            self.index = {"format_version": FORMAT_VERSION, "meta": meta or {}, "episodes": []}

    @property
    def n_frames(self) -> int:
        return int(sum(e["frames"] for e in self.index["episodes"]))

    def write_episode(self, images: np.ndarray, states: np.ndarray, actions: np.ndarray,
                      **info) -> int:
        images = np.asarray(images, dtype=np.uint8)
        states = np.asarray(states, dtype=np.float32)
        actions = np.asarray(actions, dtype=np.float32)
        assert images.ndim == 4 and images.shape[1:] == (3, 112, 336), images.shape
        assert states.shape == (len(images), 40) and actions.shape == (len(images), 2)
        ep_id = len(self.index["episodes"])
        fname = f"ep_{ep_id:06d}.npz"
        np.savez(os.path.join(self.root, "episodes", fname), images=images, states=states,
                 actions=actions, step=np.arange(len(images), dtype=np.int32))
        self.index["episodes"].append({"id": ep_id, "file": fname, "frames": int(len(images)), **info})
        self.flush()
        return ep_id

    def flush(self) -> None:
        tmp = self.index_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self.index, f, indent=1)
        os.replace(tmp, self.index_path)


def load_index(root: str) -> dict:
    with open(os.path.join(root, "index.json")) as f:
        idx = json.load(f)
    if idx.get("format_version") != FORMAT_VERSION:
        raise ValueError(f"{root}: dataset format {idx.get('format_version')} != {FORMAT_VERSION}. "
                         "Regenerate with bc_sac_collect.py (see IMPLEMENTATION_NOTES.md).")
    return idx


def make_split(episodes: Sequence[dict], fractions=(0.70, 0.15, 0.15), seed: int = 0) -> Dict[str, List[int]]:
    """Episode-level split. Episodes are shuffled once with `seed`, then assigned in order until
    each split holds its fraction of the FRAMES (so train ~ 35,000 of 50,000 frames).
    No episode is shared between splits."""
    ids = [e["id"] for e in episodes]
    frames = {e["id"]: e["frames"] for e in episodes}
    rng = random.Random(seed)
    rng.shuffle(ids)
    total = float(sum(frames.values()))
    bounds = [fractions[0], fractions[0] + fractions[1]]
    out = {"train": [], "val": [], "test": []}
    cum = 0.0
    for i in ids:
        share = cum / total
        key = "train" if share < bounds[0] else ("val" if share < bounds[1] else "test")
        out[key].append(i)
        cum += frames[i]
    return out


def write_split(root: str, fractions=(0.70, 0.15, 0.15), seed: int = 0,
                val_subset: int = 2000, val_subset_seed: int = 0, overwrite: bool = False) -> dict:
    path = os.path.join(root, "split.json")
    if os.path.exists(path) and not overwrite:
        with open(path) as f:
            return json.load(f)
    idx = load_index(root)
    split = make_split(idx["episodes"], fractions, seed)
    frames = {e["id"]: e["frames"] for e in idx["episodes"]}
    counts = {k: int(sum(frames[i] for i in v)) for k, v in split.items()}
    n_val = counts["val"]
    rng = np.random.RandomState(val_subset_seed)
    subset = sorted(rng.choice(n_val, size=min(val_subset, n_val), replace=False).tolist()) if n_val else []
    out = {"seed": seed, "fractions": list(fractions), **split, "frames": counts,
           "val_subset_seed": val_subset_seed, "val_subset": subset}
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    return out


def load_split(root: str) -> dict:
    path = os.path.join(root, "split.json")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} missing: run `python bc_sac_dataset.py split --data {root}`")
    with open(path) as f:
        return json.load(f)


def pack_split(root: str, name: str) -> Dict[str, str]:
    """Concatenate the episodes of one split into contiguous .npy files (memory-mappable)."""
    split = load_split(root)
    idx = {e["id"]: e for e in load_index(root)["episodes"]}
    ids = split[name]
    n = int(sum(idx[i]["frames"] for i in ids))
    os.makedirs(os.path.join(root, "packed"), exist_ok=True)
    paths = {k: os.path.join(root, "packed", f"{name}_{k}.npy") for k in ("images", "states", "actions")}
    imgs = np.lib.format.open_memmap(paths["images"], mode="w+", dtype=np.uint8, shape=(n, 3, 112, 336))
    sts = np.zeros((n, 40), np.float32)
    acts = np.zeros((n, 2), np.float32)
    k = 0
    for i in ids:
        with np.load(os.path.join(root, "episodes", idx[i]["file"])) as z:
            t = len(z["states"])
            imgs[k:k + t], sts[k:k + t], acts[k:k + t] = z["images"], z["states"], z["actions"]
            k += t
    imgs.flush()
    np.save(paths["states"], sts)
    np.save(paths["actions"], acts)
    return paths


def load_split_arrays(root: str, name: str, mmap: bool = True):
    """(images, states, actions) of a split; images memory-mapped unless mmap=False."""
    base = os.path.join(root, "packed", f"{name}_")
    if not os.path.exists(base + "images.npy"):
        pack_split(root, name)
    images = np.load(base + "images.npy", mmap_mode="r" if mmap else None)
    return images, np.load(base + "states.npy"), np.load(base + "actions.npy")


def load_val_subset(root: str):
    split = load_split(root)
    images, states, actions = load_split_arrays(root, "val")
    sel = np.asarray(split["val_subset"], dtype=np.int64)
    return np.asarray(images[sel]), states[sel], actions[sel]
