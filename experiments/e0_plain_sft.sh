#!/usr/bin/env bash
# Experiment 0: plain supervised fine-tuning of the 50B model.
# It is the control for every later Track E experiment.
#
#   SEED=1337 bash experiments/e0_plain_sft.sh
#   RUN=runs/e0_pilot bash experiments/e0_plain_sft.sh --max-steps 20   # pilot: memory and speed only
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

SEED="${SEED:-1337}"
DATA="data/sft/e0_smoltalk"
RUN="${RUN:-runs/e0_sft_s${SEED}}"

python -m sft.train --data-dir "$DATA" --out-dir "$RUN" --seed "$SEED" "$@"

# A pilot stops here; only a full run is evaluated.
if [[ " $* " == *" --max-steps "* ]]; then
  exit 0
fi
# Dev split only: the test split is scored once, in Phase 5.
python -m sft.ifeval --checkpoint "$RUN/final.pt" --split dev --out "$RUN/ifeval_dev.json"
python scripts/evaluate.py --checkpoint "$RUN/final.pt" --data-dir baselines/validation --out "$RUN/benchmarks.json"
python -m sft.sample --checkpoint "$RUN/final.pt" --out "$RUN/demo_answers.jsonl"
