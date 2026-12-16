#!/usr/bin/env bash
# Amendment 8: the control and e3 again on the RTX 3090 with training seed 1338.
# Same data and settings as experiments/final_3090.sh; the seed only changes the batch order
# (the model starts from the base weights and has no dropout). Each run is scored on dev, then
# both are scored on the test splits once. Finished steps are skipped on a restart.
#
#   bash experiments/seed2_3090.sh 2>&1 | tee -a runs/seed2_3090.log
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

step() { printf '\n=== %s  %s\n' "$(date '+%F %T')" "$*"; }

step "GPU"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
if ! nvidia-smi --query-gpu=name --format=csv,noheader | grep -q "3090"; then
  echo "This is not an RTX 3090; Amendment 8 is about that card." >&2
  exit 1
fi
git log -1 --oneline
for m in data/sft/e0_smoltalk/manifest.json data/sft/e3_constraints/manifest.json; do
  [[ -f "$m" ]] || { echo "$m is missing: run experiments/final_3090.sh first" >&2; exit 1; }
done
sha256sum data/sft/e0_smoltalk/manifest.json data/sft/e3_constraints/manifest.json

SEED=1338
train() {
  local script=$1 run=$2
  step "$run"
  if [[ -f "$run/demo_answers.jsonl" ]]; then echo "already done"; return; fi
  RUN="$run" SEED="$SEED" bash "$script" --resume
}
train experiments/e0_plain_sft.sh "runs/e0_sft_s${SEED}_3090"
train experiments/e3_constraints_sft.sh "runs/e3_constraints_s${SEED}_3090"

step "Test splits, once"
for name in e0_sft_s${SEED} e3_constraints_s${SEED}; do
  checkpoint="runs/${name}_3090/final.pt"
  out="runs/final_test_3090/$name"
  [[ -f "$out/ifeval_test.json" ]] || \
    python -m sft.ifeval --checkpoint "$checkpoint" --split test --out "$out/ifeval_test.json"
  [[ -f "$out/heldout_test.json" ]] || \
    python -m sft.heldout_loss --checkpoint "$checkpoint" --data-dir data/sft/e0_smoltalk --split test \
      --out "$out/heldout_test.json"
done

step "Done"
sha256sum runs/*_s${SEED}_3090/final.pt
ls -l runs/final_test_3090/*
echo "Copy runs/ to your computer before destroying the instance (part D of cloud_setup/setup_vast.sh)."
