#!/usr/bin/env bash
# Part C retention step (Amendment 6): theta(a) = base + a (e3 - base) + (C - e3).
# Take the a with the best IFEval dev score among those whose four benchmarks are within
# 2 points of the base; a = 1 is C itself, evaluated by e6_dpop.sh. No training.
#
#   bash experiments/e6_merge.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

SFT="${SFT:-runs/e3_constraints_s1337/final.pt}"
TUNED="${TUNED:-e6_dpop_s1337}"
for a in 0.25 0.50 0.75; do
  run="runs/merge_${TUNED}_a$a"
  [[ -f "$run/final.pt" ]] || python -m sft.merge_deltas --sft "$SFT" --tuned "runs/$TUNED/final.pt" --a "$a" --out "$run/final.pt"
  # benchmarks.json is written last, so it marks a finished evaluation.
  [[ -f "$run/benchmarks.json" ]] && continue
  python -m sft.ifeval --checkpoint "$run/final.pt" --split dev --out "$run/ifeval_dev.json"
  python -m sft.heldout_loss --checkpoint "$run/final.pt" --data-dir data/sft/e0_smoltalk --split dev --out "$run/heldout_dev.json"
  python scripts/evaluate.py --checkpoint "$run/final.pt" --data-dir baselines/validation --out "$run/benchmarks.json"
done
