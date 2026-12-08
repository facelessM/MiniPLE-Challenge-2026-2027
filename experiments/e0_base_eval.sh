#!/usr/bin/env bash
# Reference scores of the untuned 50B model, measured on our machine with the
# same evaluation code as every fine-tuned model.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

BASE="baselines/50b/final_l3_mix.pt"
OUT="runs/e0_base"
mkdir -p "$OUT"

# Dev split only: the test split is scored once, in Phase 5.
python -m sft.ifeval --checkpoint "$BASE" --split dev --out "$OUT/ifeval_dev.json"
python scripts/evaluate.py --checkpoint "$BASE" --data-dir baselines/validation --out "$OUT/benchmarks.json"
python -m sft.sample --checkpoint "$BASE" --out "$OUT/demo_answers.jsonl"
