"""Scale the SFT change and keep the preference change (Part C, retention step).

    python -m sft.merge_deltas --sft runs/e3_constraints_s1337/final.pt --tuned runs/e6_dpop_s1337/final.pt \\
        --a 0.5 --out runs/e6_merge_a0.50/final.pt

    theta(a) = base + a * (sft - base) + (tuned - sft)

The SFT stage is what moves ARC-Easy; the preference stage is a small change on
top of it. Plain averaging with the base, (1 - a) base + a tuned, would shrink
both. Treating the two changes as separate vectors is task arithmetic (Ilharco
et al., arXiv:2212.04089). a = 1 gives the tuned model back, a = 0 the base plus
the preference change alone. No training is involved; the output records its
three parents.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sft.prepare import sha256_file


def merge(base: dict, sft: dict, tuned: dict, a: float) -> dict:
    if not base.keys() == sft.keys() == tuned.keys() or any(
            base[k].shape != sft[k].shape or base[k].shape != tuned[k].shape for k in base):
        raise ValueError("The three checkpoints do not have the same parameters")
    merged = {}
    for k in base:
        if tuned[k].is_floating_point():
            b, s, t = base[k].double(), sft[k].double(), tuned[k].double()
            merged[k] = (b + a * (s - b) + (t - s)).to(tuned[k].dtype)
        else:
            merged[k] = tuned[k]
    return merged


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", type=Path, default=Path("baselines/50b/final_l3_mix.pt"))
    parser.add_argument("--sft", type=Path, required=True, help="Checkpoint the preference stage started from")
    parser.add_argument("--tuned", type=Path, required=True, help="Checkpoint written by sft.dpo")
    parser.add_argument("--a", type=float, required=True, help="Weight of the SFT change, 0 to 1")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if not 0 <= args.a <= 1:
        parser.error("--a must be between 0 and 1")
    if args.out.exists():
        parser.error(f"{args.out} already exists")

    # Only load instructor or self-produced checkpoints: they are pickles.
    tuned = torch.load(args.tuned, map_location="cpu", weights_only=False)
    base_sha256, sft_sha256 = sha256_file(args.base), sha256_file(args.sft)
    if tuned.get("dpo", {}).get("init_checkpoint_sha256") != sft_sha256:
        raise SystemExit(f"{args.tuned} was not trained from {args.sft}")
    sft = torch.load(args.sft, map_location="cpu", weights_only=False)
    if sft["sft"]["base_checkpoint_sha256"] != base_sha256:
        raise SystemExit(f"{args.sft} was not trained from {args.base}")
    base = torch.load(args.base, map_location="cpu", weights_only=False)
    tuned["model"] = merge(base["model"], sft["model"], tuned["model"], args.a)
    tuned["merge"] = {"a": args.a, "base_checkpoint_sha256": base_sha256,
                      "sft_checkpoint": str(args.sft), "sft_checkpoint_sha256": sft_sha256,
                      "tuned_checkpoint": str(args.tuned), "tuned_checkpoint_sha256": sha256_file(args.tuned)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(tuned, args.out)
    print(f"{args.out}: a={args.a}, SHA256 {sha256_file(args.out)}")


if __name__ == "__main__":
    main()
