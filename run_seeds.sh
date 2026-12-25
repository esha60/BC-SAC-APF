#!/usr/bin/env bash
# Train one configuration with the three seeds of Section V-D, then evaluate the final
# checkpoints under C1 (filter on and off). Usage: ./run_seeds.sh [config] [data_dir]
set -euo pipefail
CONFIG="${1:-full}"
DATA="${2:-data/demos}"
for SEED in 42 123 7; do
  python bc_sac_train.py --config "$CONFIG" --seed "$SEED" --data "$DATA" --out runs
done
for SEED in 42 123 7; do
  CKPT="runs/$CONFIG/seed_$SEED/final.pt"
  python bc_sac_inference.py eval --ckpt "$CKPT" --condition C1 --filter on
  python bc_sac_inference.py eval --ckpt "$CKPT" --condition C1 --filter off
done
