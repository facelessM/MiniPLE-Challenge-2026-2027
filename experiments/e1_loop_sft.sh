#!/usr/bin/env bash
# Experiment 1: looped SFT (sft/loop_model.py) against the plain SFT control.
# Same data, seed, batch order and schedule as e0_plain_sft.sh; only the loop differs.
#
#   SEED=1337 bash experiments/e1_loop_sft.sh
#   RUN=runs/e1_pilot bash experiments/e1_loop_sft.sh --max-steps 20   # memory and speed only
#
# Training draws r from 1..4 each step (the cap grows over the first 25% of steps).
# Activation checkpointing keeps r = 4 inside 24 GB; it changes speed, not the result.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

SEED="${SEED:-1337}"
DATA="data/sft/e0_smoltalk"
RUN="${RUN:-runs/e1_loop_s${SEED}}"

python -m sft.train --data-dir "$DATA" --out-dir "$RUN" --seed "$SEED" \
  --loop-r 4 --loop-sampling uniform --loop-ramp-frac 0.25 --loop-gain 10 --loop-eval-r 1,2,4 \
  --grad-checkpointing "$@"

if [[ " $* " == *" --max-steps "* ]]; then
  exit 0
fi
# The pilot decision uses held-out dev loss at each r: does looping lower it, and
# does r = 2 beat both r = 1 and the plain control?
for r in 1 2 4; do
  python -m sft.heldout_loss --checkpoint "$RUN/final.pt" --data-dir "$DATA" --split dev \
    --recurrence "$r" --out "$RUN/heldout_dev_r${r}.json"
done
python -m sft.check_generation --checkpoint "$RUN/final.pt" --recurrence 2 --ifeval-dev 20 \
  --out "$RUN/generation_check_r2.json"
python -m sft.ifeval --checkpoint "$RUN/final.pt" --recurrence 2 --split dev --out "$RUN/ifeval_dev_r2.json"
python -m sft.evaluate_l2 --checkpoint "$RUN/final.pt" --recurrence 2 --out "$RUN/l2_r2.json"
python scripts/evaluate.py --checkpoint "$RUN/final.pt" --recurrence 2 --data-dir baselines/validation \
  --out "$RUN/benchmarks_r2.json"
python -m sft.sample --checkpoint "$RUN/final.pt" --recurrence 2 --out "$RUN/demo_answers_r2.jsonl"
