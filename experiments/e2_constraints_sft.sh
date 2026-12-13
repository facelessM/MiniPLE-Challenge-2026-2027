#!/usr/bin/env bash
# Experiment 2: plain SFT on the same conversations as the control, half of whose
# user turns now carry a checkable constraint (sft/add_constraints.py).
# See Amendment 1 in experiments/PROPOSAL.md. Dev and test splits are unchanged.
#
#   python -m sft.add_constraints --source data/sft/e0_smoltalk --out-dir data/sft/e2_constraints
#   SEED=1337 bash experiments/e2_constraints_sft.sh --resume
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

SEED="${SEED:-1337}"
export SEED DATA="data/sft/e2_constraints" RUN="${RUN:-runs/e2_constraints_s${SEED}}"
bash experiments/e0_plain_sft.sh "$@"
