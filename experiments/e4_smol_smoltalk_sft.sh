#!/usr/bin/env bash
# Experiment 4: plain SFT on Smol-SmolTalk, the data its authors recommend for models
# under 1B parameters. Declared exception to the stopping rule: Amendment 3 in
# experiments/PROPOSAL.md.
#
#   python -m sft.prepare --recipe sft/recipes/e4_smol_smoltalk.json
#   SEED=1337 bash experiments/e4_smol_smoltalk_sft.sh --resume
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

SEED="${SEED:-1337}"
export SEED DATA="data/sft/e4_smol_smoltalk" RUN="${RUN:-runs/e4_smol_smoltalk_s${SEED}}"
bash experiments/e0_plain_sft.sh "$@"
if [[ " $* " == *" --max-steps "* ]]; then
  exit 0
fi
# The control's dev split too, so that the two losses can be compared.
python -m sft.heldout_loss --checkpoint "$RUN/final.pt" --data-dir data/sft/e0_smoltalk --split dev --out "$RUN/heldout_e0_dev.json"
