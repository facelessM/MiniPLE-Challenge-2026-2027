"""Paired bootstrap comparison of two checkpoints on the same items.

    python -m sft.compare ifeval runs/e0_base/ifeval_dev_samples.jsonl \
        runs/e0_sft_s1337/ifeval_dev_samples.jsonl --out runs/compare/base_vs_sft_ifeval_dev.json
    python -m sft.compare loss runs/e0_sft_s1337/heldout_dev_conversations.jsonl \
        runs/e1_loop_s1337/heldout_dev_conversations.jsonl --out runs/compare/loop_vs_plain_loss_dev.json

Every difference is B minus A. Both files must hold exactly the same items
(IFEval prompt keys or conversation hashes), so each item is compared with
itself: one bootstrap sample resamples items with replacement and applies the
same draw to A and B.

ifeval: prompt-level accuracy is a mean over prompts. Instruction-level
accuracy is a ratio (instructions followed / instructions) and a prompt keeps
its instructions together when resampled. Strict and loose are both reported.

loss: token-weighted assistant loss, sum of losses / sum of tokens, with each
conversation resampled whole. Lower is better, so B better than A means a
negative difference.

The interval is the 2.5-97.5 percentile range of the bootstrap differences.
Comparisons over several seeds need a rule fixed in the pre-registration; this
script compares two files.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

IFEVAL_METRICS = ("prompt_level_strict", "inst_level_strict", "prompt_level_loose", "inst_level_loose")


def read_rows(path: Path) -> dict:
    rows = {}
    for line in path.read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            if row["key"] in rows:
                raise ValueError(f"{path}: item {row['key']} appears twice")
            rows[row["key"]] = row
    return rows


def paired(a: dict, b: dict) -> list:
    if set(a) != set(b):
        raise ValueError(f"The two files hold different items: {len(set(a) - set(b))} only in A, "
                         f"{len(set(b) - set(a))} only in B")
    return sorted(a, key=str)


def ratio_bootstrap(num_a, den_a, num_b, den_b, samples: int, seed: int, chunk: int = 1000):
    """Point estimate and bootstrap draws of sum(num_b)/sum(den_b) - sum(num_a)/sum(den_a)."""
    arrays = [np.asarray(x, dtype=np.float64) for x in (num_a, den_a, num_b, den_b)]
    n = len(arrays[0])
    point = arrays[2].sum() / arrays[3].sum() - arrays[0].sum() / arrays[1].sum()
    rng = np.random.default_rng(seed)
    draws = []
    for start in range(0, samples, chunk):
        idx = rng.integers(0, n, size=(min(chunk, samples - start), n))
        na, da, nb, db = (x[idx].sum(axis=1) for x in arrays)
        draws.append(nb / db - na / da)
    return float(point), np.concatenate(draws)


def summarize(name, point, draws, a_value, b_value) -> dict:
    low, high = np.percentile(draws, [2.5, 97.5])
    return {"metric": name, "a": a_value, "b": b_value, "difference": point,
            "ci95": [float(low), float(high)], "bootstrap_sd": float(draws.std(ddof=1))}


def compare_ifeval(a: dict, b: dict, samples: int, seed: int) -> list[dict]:
    keys = paired(a, b)
    results = []
    for metric in IFEVAL_METRICS:
        if not all(metric in a[k] and metric in b[k] for k in keys):
            continue
        if metric.startswith("prompt"):
            num_a = [float(a[k][metric]) for k in keys]
            num_b = [float(b[k][metric]) for k in keys]
            den_a = den_b = [1.0] * len(keys)
        else:
            num_a = [sum(map(float, a[k][metric])) for k in keys]
            num_b = [sum(map(float, b[k][metric])) for k in keys]
            den_a = [len(a[k][metric]) for k in keys]
            den_b = [len(b[k][metric]) for k in keys]
            if den_a != den_b:
                raise ValueError(f"{metric}: the same prompt has a different number of instructions")
        point, draws = ratio_bootstrap(num_a, den_a, num_b, den_b, samples, seed)
        results.append(summarize(metric, point, draws, sum(num_a) / sum(den_a), sum(num_b) / sum(den_b)))
    return results


def compare_loss(a: dict, b: dict, samples: int, seed: int) -> list[dict]:
    keys = paired(a, b)
    den_a = [a[k]["tokens"] for k in keys]
    den_b = [b[k]["tokens"] for k in keys]
    if den_a != den_b:
        raise ValueError("The same conversation has a different number of assistant tokens")
    num_a = [a[k]["loss_sum"] for k in keys]
    num_b = [b[k]["loss_sum"] for k in keys]
    point, draws = ratio_bootstrap(num_a, den_a, num_b, den_b, samples, seed)
    return [summarize("assistant_loss", point, draws, sum(num_a) / sum(den_a), sum(num_b) / sum(den_b))]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("kind", choices=("ifeval", "loss"))
    parser.add_argument("a", type=Path, help="Reference: *_samples.jsonl or *_conversations.jsonl")
    parser.add_argument("b", type=Path, help="Candidate, same kind of file")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args(argv)
    if args.samples < 100:
        parser.error("--samples must be at least 100")
    a, b = read_rows(args.a), read_rows(args.b)
    compare = compare_ifeval if args.kind == "ifeval" else compare_loss
    report = {"kind": args.kind, "a": str(args.a), "b": str(args.b), "items": len(paired(a, b)),
              "difference": "b - a", "samples": args.samples, "seed": args.seed,
              "results": compare(a, b, args.samples, args.seed)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    main()
