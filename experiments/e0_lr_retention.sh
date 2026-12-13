#!/usr/bin/env bash
# Retention check that fixes the SFT learning rate (plan 1C).
#
# Rule, written before these scores existed: use AdamW 1.8e-4 if none of the four
# benchmarks drops by more than 2 points from the untuned base (the retention limit
# of the plan). Otherwise apply the same check to 6e-5. If that fails too, stop and
# discuss. The checkpoints are the 150-step sweep runs, so passing does not guarantee
# that the full run (1,018 steps) stays within the limit.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

BASE="runs/e0_base/benchmarks.json"   # from experiments/e0_base_eval.sh
for name in triple default; do
  run="runs/e0_lr_$name"
  if [[ ! -f "$run/benchmarks.json" ]]; then
    python scripts/evaluate.py --checkpoint "$run/final.pt" --data-dir baselines/validation \
      --out "$run/benchmarks.json"
  fi
  if python - "$BASE" "$run/benchmarks.json" <<'PY'
import json, sys
base, tuned = (json.load(open(path))["results"] for path in sys.argv[1:])
ok = True
for task, metric in (("hellaswag", "acc_norm,none"), ("piqa", "acc,none"),
                     ("arc_easy", "acc,none"), ("arc_challenge", "acc_norm,none")):
    b, t = 100 * base[task][metric], 100 * tuned[task][metric]
    ok &= t - b >= -2
    print(f"{task:14} {metric:14} base {b:.2f}  tuned {t:.2f}  change {t - b:+.2f}")
sys.exit(0 if ok else 3)
PY
  then
    echo "PASS: $run keeps every benchmark within 2 points"
    exit 0
  else
    status=$?
    [[ $status == 3 ]] || exit "$status"  # a crash is not a failed check
    echo "FAIL: $run drops more than 2 points on at least one benchmark"
  fi
done
echo "Neither rate passes: stop and discuss"
