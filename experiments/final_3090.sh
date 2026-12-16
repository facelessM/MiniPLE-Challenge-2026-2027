#!/usr/bin/env bash
# Amendment 7: the final runs again on an RTX 3090, as the course asks.
# Base, control and e3 on one card: the base is scored, the control and e3 are trained with the
# settings of their A10 runs and scored on dev, then all three are scored on the test splits once.
# Run it inside tmux. Finished steps are skipped on a restart and a stopped training resumes
# from its latest.pt, so after an interruption the same command continues.
#
#   mkdir -p runs && bash experiments/final_3090.sh 2>&1 | tee -a runs/final_3090.log
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

step() { printf '\n=== %s  %s\n' "$(date '+%F %T')" "$*"; }

step "GPU"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
if ! nvidia-smi --query-gpu=name --format=csv,noheader | grep -q "3090"; then
  echo "This is not an RTX 3090; Amendment 7 is about that card." >&2
  exit 1
fi
git log -1 --oneline

BASE="baselines/50b/final_l3_mix.pt"
SEED=1337

step "Data"
[[ -f data/sft/e0_smoltalk/manifest.json ]] || python -m sft.prepare --recipe sft/recipes/e0_smoltalk.json
[[ -f data/sft/e3_constraints/manifest.json ]] || \
  python -m sft.add_constraints --source data/sft/e0_smoltalk --wording varied --out-dir data/sft/e3_constraints
sha256sum data/sft/e0_smoltalk/manifest.json data/sft/e3_constraints/manifest.json

step "Base on this card: generation check, IFEval dev, benchmarks"
OUT="runs/e0_base_3090"
mkdir -p "$OUT"
[[ -f "$OUT/generation_check.json" ]] || \
  python -m sft.check_generation --checkpoint "$BASE" --ifeval-dev 20 --out "$OUT/generation_check.json"
[[ -f "$OUT/ifeval_dev.json" ]] || python -m sft.ifeval --checkpoint "$BASE" --split dev --out "$OUT/ifeval_dev.json"
[[ -f "$OUT/benchmarks.json" ]] || \
  python scripts/evaluate.py --checkpoint "$BASE" --data-dir baselines/validation --out "$OUT/benchmarks.json"

# Each script trains, then writes the dev scores; demo_answers.jsonl is its last file.
train() {
  local script=$1 run=$2
  step "$run"
  if [[ -f "$run/demo_answers.jsonl" ]]; then echo "already done"; return; fi
  RUN="$run" SEED="$SEED" bash "$script" --resume
}
train experiments/e0_plain_sft.sh "runs/e0_sft_s${SEED}_3090"
train experiments/e3_constraints_sft.sh "runs/e3_constraints_s${SEED}_3090"

step "Test splits, once"
for name in e0_base e0_sft_s${SEED} e3_constraints_s${SEED}; do
  checkpoint="runs/${name}_3090/final.pt"
  [[ "$name" == e0_base ]] && checkpoint="$BASE"
  out="runs/final_test_3090/$name"
  [[ -f "$out/ifeval_test.json" ]] || \
    python -m sft.ifeval --checkpoint "$checkpoint" --split test --out "$out/ifeval_test.json"
  [[ -f "$out/heldout_test.json" ]] || \
    python -m sft.heldout_loss --checkpoint "$checkpoint" --data-dir data/sft/e0_smoltalk --split test \
      --out "$out/heldout_test.json"
done

step "Done"
sha256sum runs/*_3090/final.pt
ls -l runs/final_test_3090/*
echo "Copy runs/ to your computer before destroying the instance (part D of cloud_setup/setup_vast.sh)."
