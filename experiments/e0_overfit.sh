#!/usr/bin/env bash
# Overfit check (plan 1A): the trainer must memorise one tiny batch.
# Eight training conversations, one per-epoch batch, 200 updates, higher LR.
# Pass: final loss on those same conversations below 0.1. A wrong mask, target
# shift or gradient would stop it well above that. Not a result about the model.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

SOURCE="data/sft/e0_smoltalk"
DATA="data/sft/e0_overfit8"
RUN="${RUN:-runs/e0_overfit}"

python - "$SOURCE" "$DATA" <<'PY'
from pathlib import Path
import sys
sys.path.insert(0, ".")
from sft.data import ConversationSplit, write_split

source, out = map(Path, sys.argv[1:])
out.mkdir(parents=True, exist_ok=True)
train = ConversationSplit(source, "train")
rows = [tuple(part.tolist() for part in train[i]) for i in range(8)]
for split in ("train", "dev"):  # dev is the same batch on purpose
    write_split(out, split, rows)
PY

python -m sft.train --data-dir "$DATA" --out-dir "$RUN" --epochs 200 --accum 1 \
  --lr 3e-4 --muon-lr 4e-4 --eval-every 50 --save-every 0 "$@"

python - "$RUN/summary.json" <<'PY'
import json
import sys
loss = json.load(open(sys.argv[1]))["final_dev_loss"]
print(f"overfit check: final loss {loss:.4f} -> {'PASS' if loss < 0.1 else 'FAIL'}")
sys.exit(loss >= 0.1)
PY
