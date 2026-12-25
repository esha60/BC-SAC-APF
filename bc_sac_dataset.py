#!/usr/bin/env python3
"""Prepare the demonstration dataset.

    python bc_sac_dataset.py split   --data data/demos     # episode-level 70/15/15, seed 0
    python bc_sac_dataset.py pack    --data data/demos     # contiguous train/val/test arrays
    python bc_sac_dataset.py info    --data data/demos
"""
from __future__ import annotations

import argparse
import json

from wirin.config import Config
from wirin.dataset import load_index, load_split, pack_split, write_split


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["split", "pack", "info"])
    p.add_argument("--data", default="data/demos")
    p.add_argument("--overwrite", action="store_true", help="re-draw an existing split (avoid)")
    a = p.parse_args()
    d = Config().data
    if a.cmd == "split":
        s = write_split(a.data, d.split_fractions, d.split_seed, d.val_subset, d.val_subset_seed, a.overwrite)
        print(json.dumps({k: (len(v) if isinstance(v, list) else v) for k, v in s.items()}, indent=1))
    elif a.cmd == "pack":
        for name in ("train", "val", "test"):
            print(name, pack_split(a.data, name))
    else:
        idx = load_index(a.data)
        print(f"episodes {len(idx['episodes'])}, frames {sum(e['frames'] for e in idx['episodes'])}")
        try:
            print("split frames:", load_split(a.data)["frames"])
        except FileNotFoundError as e:
            print(e)


if __name__ == "__main__":
    main()
