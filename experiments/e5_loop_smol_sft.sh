#!/usr/bin/env bash
# Experiment 5: looped SFT on the Smol-SmolTalk data, with a gate gain large enough for
# the gate to open. Control: e4_smol_smoltalk_s1337. See Amendment 4 in experiments/PROPOSAL.md.
#
#   GAIN=100 RUN=runs/e5_gate_g100 bash experiments/e5_loop_smol_sft.sh --max-steps 150   # gate test
#   GAIN=100 bash experiments/e5_loop_smol_sft.sh --resume
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

SEED="${SEED:-1337}"
GAIN="${GAIN:?set GAIN, the gate gain}"
DATA="data/sft/e4_smol_smoltalk"
RUN="${RUN:-runs/e5_loop_smol_s${SEED}}"

python -m sft.train --data-dir "$DATA" --out-dir "$RUN" --seed "$SEED" \
  --loop-r 4 --loop-sampling uniform --loop-ramp-frac 0.25 --loop-gain "$GAIN" --loop-eval-r 1,2,4 \
  --grad-checkpointing "$@"

if [[ " $* " == *" --max-steps "* ]]; then
  exit 0
fi
for r in 1 2 4; do
  python -m sft.heldout_loss --checkpoint "$RUN/final.pt" --data-dir "$DATA" --split dev \
    --recurrence "$r" --out "$RUN/heldout_dev_r${r}.json"
done
python scripts/evaluate.py --checkpoint "$RUN/final.pt" --recurrence 2 --data-dir baselines/validation \
  --out "$RUN/benchmarks_r2.json"
python -m sft.ifeval --checkpoint "$RUN/final.pt" --recurrence 2 --split dev --out "$RUN/ifeval_dev_r2.json"
python -m sft.evaluate_l2 --checkpoint "$RUN/final.pt" --recurrence 2 --out "$RUN/l2_r2.json"
