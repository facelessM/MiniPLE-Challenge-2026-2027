#!/usr/bin/env bash
# Learning-rate sweep for plain SFT (plan 1C): three values, one seed, short runs.
# Both peak rates (AdamW and Muon) are scaled together from the trainer's defaults.
# Each run is a complete short schedule of 150 steps on the same batches.
#
# The choice uses the final dev loss only. Two limits to keep in mind: short runs
# favour high rates, and dev loss does not show what is forgotten (benchmarks, L2 CE).
# If the best value is at an edge of the range, extend the range before choosing.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

DATA="data/sft/e0_smoltalk"
# name, AdamW peak, Muon peak: one third of the default, the default, three times the default
while read -r name lr muon_lr; do
  run="runs/e0_lr_$name"
  python -m sft.train --data-dir "$DATA" --out-dir "$run" --seed 1337 --max-steps 150 \
    --lr "$lr" --muon-lr "$muon_lr" --resume
  # Also checks the decision to keep the original chat-token embeddings (plan 1B).
  python experiments/end_token_check.py --checkpoint "$run/final.pt" --data-dir "$DATA" \
    --out "$run/end_token.json"
done <<'RUNS'
third   2e-5   2.6667e-5
default 6e-5   8e-5
triple  1.8e-4 2.4e-4
RUNS
