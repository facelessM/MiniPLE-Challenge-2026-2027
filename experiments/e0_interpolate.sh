#!/usr/bin/env bash
# Interpolate base and SFT weights when an SFT run exceeds the 2-point benchmark limit.
# Pre-registered in experiments/PROPOSAL.md, Part A: take the a with the best IFEval dev
# score among those inside the limit. No training.
#
#   TUNED=e0_sft_s1337 bash experiments/e0_interpolate.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

TUNED="${TUNED:-e0_sft_s1337}"
for a in 0.25 0.50 0.75; do
  run="runs/interp_${TUNED}_a$a"
  [[ -f "$run/final.pt" ]] || python -m sft.interpolate --tuned "runs/$TUNED/final.pt" --a "$a" --out "$run/final.pt"
  # benchmarks.json is written last, so it marks a finished evaluation.
  [[ -f "$run/benchmarks.json" ]] && continue
  python -m sft.ifeval --checkpoint "$run/final.pt" --split dev --out "$run/ifeval_dev.json"
  python -m sft.heldout_loss --checkpoint "$run/final.pt" --data-dir data/sft/e0_smoltalk --split dev --out "$run/heldout_dev.json"
  python scripts/evaluate.py --checkpoint "$run/final.pt" --data-dir baselines/validation --out "$run/benchmarks.json"
done
