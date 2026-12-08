"""Freeze the IFEval development/test split, once, before any IFEval run.

    python -m sft.ifeval_split --revision <google/IFEval commit> --out sft/ifeval_split.json

The 541 prompts are ranked by SHA256("<seed>:<key>") and the first --dev-size
go to dev, the rest to test. Dev is used for every decision; test is scored
once, for the final report. The file records the dataset revision, the
harness index of every prompt (its row in that revision) and how many prompts
of each instruction type fall in each split. sft.ifeval reads this file and
never recomputes the split.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

DATASET = "google/IFEval"


def split_rows(rows: list[dict], dev_size: int, seed: int) -> dict[str, list[dict]]:
    """Rows are dicts with "key" and "instruction_id_list", in dataset order."""
    keys = [row["key"] for row in rows]
    if len(set(keys)) != len(keys):
        raise ValueError("IFEval keys are not unique")
    if not 0 < dev_size < len(rows):
        raise ValueError("dev size must leave both splits non-empty")
    order = sorted(range(len(rows)),
                   key=lambda i: hashlib.sha256(f"{seed}:{rows[i]['key']}".encode()).hexdigest())
    chosen = {"dev": sorted(order[:dev_size]), "test": sorted(order[dev_size:])}
    return {
        name: {
            "indices": indices,
            "keys": [rows[i]["key"] for i in indices],
            "instruction_types": dict(sorted(Counter(
                t for i in indices for t in rows[i]["instruction_id_list"]).items())),
        }
        for name, indices in chosen.items()
    }


def load_split(path: Path, name: str) -> tuple[str, list[int], list[int]]:
    """Return (dataset revision, harness indices, keys) of one frozen split."""
    frozen = json.loads(path.read_text())
    if name not in ("dev", "test"):
        raise ValueError(f"unknown IFEval split {name!r}")
    return frozen["revision"], frozen[name]["indices"], frozen[name]["keys"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--revision", required=True, help="google/IFEval commit SHA")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dev-size", type=int, default=270)
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"{args.out} exists; the split is frozen and is never regenerated")

    from datasets import load_dataset
    rows = list(load_dataset(DATASET, split="train", revision=args.revision))
    splits = split_rows(rows, args.dev_size, args.seed)
    frozen = {"dataset": DATASET, "revision": args.revision, "prompts": len(rows),
              "rule": "rank by sha256('<seed>:<key>'); first dev_size are dev, the rest test",
              "seed": args.seed, "dev_size": args.dev_size, **splits}
    args.out.write_text(json.dumps(frozen, indent=1) + "\n")
    print({name: len(splits[name]["indices"]) for name in splits})


if __name__ == "__main__":
    main()
