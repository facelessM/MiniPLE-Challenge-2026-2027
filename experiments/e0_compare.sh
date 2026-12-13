#!/usr/bin/env bash
# Experiment 0: base model (A) against plain SFT (B), paired on the same dev items.
# Run it after e0_base_eval.sh and e0_plain_sft.sh have finished.
#
#   SEED=1337 bash experiments/e0_compare.sh
#
# Every difference is B - A with a paired bootstrap 95% interval (sft.compare).
# Dev only: the test split is scored once, in Phase 5.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

SEED="${SEED:-1337}"
BASE_RUN="${BASE_RUN:-runs/e0_base}"
SFT_RUN="${SFT_RUN:-runs/e0_sft_s${SEED}}"
OUT="${OUT:-runs/compare/e0_base_vs_sft_s${SEED}}"

inputs=(
  "$BASE_RUN/ifeval_dev_samples.jsonl"
  "$BASE_RUN/ifeval_dev_raw_samples.jsonl"
  "$BASE_RUN/heldout_dev_conversations.jsonl"
  "$SFT_RUN/ifeval_dev_samples.jsonl"
  "$SFT_RUN/heldout_dev_conversations.jsonl"
)
for path in "${inputs[@]}"; do
  if [[ ! -f "$path" ]]; then
    echo "Missing $path: run experiments/e0_base_eval.sh and experiments/e0_plain_sft.sh first" >&2
    exit 1
  fi
done
mkdir -p "$OUT"

# Main comparison: both models in the chat format, like for like.
python -m sft.compare ifeval "$BASE_RUN/ifeval_dev_samples.jsonl" "$SFT_RUN/ifeval_dev_samples.jsonl" \
  --out "$OUT/ifeval_dev_chat.json"
# The base model never saw the chat tokens, so it is also compared in the raw
# format it was pretrained on. Report it under its own name, next to the main one.
python -m sft.compare ifeval "$BASE_RUN/ifeval_dev_raw_samples.jsonl" "$SFT_RUN/ifeval_dev_samples.jsonl" \
  --out "$OUT/ifeval_dev_raw_base.json"
# Held-out assistant loss on the same dev conversations (lower is better).
python -m sft.compare loss "$BASE_RUN/heldout_dev_conversations.jsonl" "$SFT_RUN/heldout_dev_conversations.jsonl" \
  --out "$OUT/heldout_loss_dev.json"
