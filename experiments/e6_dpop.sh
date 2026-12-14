#!/usr/bin/env bash
# Part C: preference pairs that differ only in the constraint, trained with DPO-Positive
# from experiment 3. See Amendment 6 in experiments/PROPOSAL.md and experiments/PART_C.md.
#
#   SEED=1337 bash experiments/e6_dpop.sh
#   RUN=runs/e6_pilot bash experiments/e6_dpop.sh --max-steps 20   # pilot: memory and speed only
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

SEED="${SEED:-1337}"
INIT="${INIT:-runs/e3_constraints_s1337/final.pt}"
PAIRS="${PAIRS:-data/pairs/e6_pairs}"
RUN="${RUN:-runs/e6_dpop_s${SEED}}"

# The pair set is built once and checked against Amendment 6 before any training.
[[ -f "$PAIRS/manifest.json" ]] || python -m sft.make_pairs --source data/sft/e0_smoltalk --out-dir "$PAIRS"

python -m sft.dpo --pairs-dir "$PAIRS" --init "$INIT" --sft-data-dir data/sft/e0_smoltalk \
  --out-dir "$RUN" --seed "$SEED" "$@"

# A pilot stops here; only a full run is evaluated.
if [[ " $* " == *" --max-steps "* ]]; then
  exit 0
fi
python -m sft.check_generation --checkpoint "$RUN/final.pt" --ifeval-dev 20 --out "$RUN/generation_check.json"
# Dev split only: the test split is scored once, at the end.
python -m sft.ifeval --checkpoint "$RUN/final.pt" --split dev --out "$RUN/ifeval_dev.json"
python -m sft.heldout_loss --checkpoint "$RUN/final.pt" --data-dir data/sft/e0_smoltalk --split dev --out "$RUN/heldout_dev.json"
python -m sft.evaluate_l2 --checkpoint "$RUN/final.pt" --out "$RUN/l2.json"
python scripts/evaluate.py --checkpoint "$RUN/final.pt" --data-dir baselines/validation --out "$RUN/benchmarks.json"
python -m sft.sample --checkpoint "$RUN/final.pt" --out "$RUN/demo_answers.jsonl"
python -m sft.ifeval_diagnose --runs e3_constraints_s1337 "$(basename "$RUN")" --out "$RUN/ifeval_dev_diagnosis.json"
