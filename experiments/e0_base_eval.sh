#!/usr/bin/env bash
# Reference scores of the untuned 50B model, measured on our machine with the
# same evaluation code as every fine-tuned model.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

BASE="baselines/50b/final_l3_mix.pt"
DATA="data/sft/e0_smoltalk"
OUT="runs/e0_base"
mkdir -p "$OUT"

# Cached generation must give the same answers as full recomputation before
# any IFEval number is trusted; read generation_check*.json first.
python -m sft.check_generation --checkpoint "$BASE" --ifeval-dev 20 --out "$OUT/generation_check.json"
python -m sft.check_generation --checkpoint "$BASE" --ifeval-dev 20 --prompt-format raw \
  --out "$OUT/generation_check_raw.json"

# Dev split only: the test split is scored once, in Phase 5.
# The base model never saw the chat tokens, so it is scored in both formats.
python -m sft.ifeval --checkpoint "$BASE" --split dev --out "$OUT/ifeval_dev.json"
python -m sft.ifeval --checkpoint "$BASE" --split dev --prompt-format raw --out "$OUT/ifeval_dev_raw.json"
python -m sft.heldout_loss --checkpoint "$BASE" --data-dir "$DATA" --split dev --out "$OUT/heldout_dev.json"
python -m sft.evaluate_l2 --checkpoint "$BASE" --out "$OUT/l2.json"
python scripts/evaluate.py --checkpoint "$BASE" --data-dir baselines/validation --out "$OUT/benchmarks.json"
python -m sft.sample --checkpoint "$BASE" --out "$OUT/demo_answers.jsonl"
