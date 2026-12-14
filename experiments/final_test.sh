#!/usr/bin/env bash
# Phase 5: score the untouched test splits, once (Amendment 5 in experiments/PROPOSAL.md).
# The scorers refuse to overwrite a test result, and finished files are skipped on a restart.
#
#   bash experiments/final_test.sh                 # all models of Amendment 5
#   bash experiments/final_test.sh e0_base         # one model, to run them in parallel
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

MODELS=(e0_base e0_sft_s1337 e2_constraints_s1337 e3_constraints_s1337 e4_smol_smoltalk_s1337 interp_e0_sft_s1337_a0.25)
for name in "${@:-${MODELS[@]}}"; do
  checkpoint="runs/$name/final.pt"
  [[ "$name" == e0_base ]] && checkpoint="baselines/50b/final_l3_mix.pt"
  out="runs/final_test/$name"
  [[ -f "$out/ifeval_test.json" ]] || \
    python -m sft.ifeval --checkpoint "$checkpoint" --split test --out "$out/ifeval_test.json"
  [[ -f "$out/heldout_test.json" ]] || \
    python -m sft.heldout_loss --checkpoint "$checkpoint" --data-dir data/sft/e0_smoltalk --split test --out "$out/heldout_test.json"
done
