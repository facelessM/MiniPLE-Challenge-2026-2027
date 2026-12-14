#!/usr/bin/env bash
# Experiment 3: as experiment 2, but every constraint is worded in many ways and four
# more kinds are taught. See Amendment 2 in experiments/PROPOSAL.md. Dev and test
# splits are unchanged.
#
#   python -m sft.add_constraints --source data/sft/e0_smoltalk --wording varied --out-dir data/sft/e3_constraints
#   SEED=1337 bash experiments/e3_constraints_sft.sh --resume
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

SEED="${SEED:-1337}"
export SEED DATA="data/sft/e3_constraints" RUN="${RUN:-runs/e3_constraints_s${SEED}}"
bash experiments/e0_plain_sft.sh "$@"
