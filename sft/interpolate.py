"""Average a fine-tuned checkpoint with its base: (1 - a) x base + a x tuned.

    python -m sft.interpolate --tuned runs/e0_sft_s1337/final.pt --a 0.5 --out runs/e0_interp_a0.50/final.pt

a = 0 is the base and a = 1 the tuned model. No training is involved; the output
records both parents, so evaluators report its lineage.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sft.prepare import sha256_file


def interpolate(base: dict, tuned: dict, a: float) -> dict:
    if base.keys() != tuned.keys() or any(base[k].shape != tuned[k].shape for k in base):
        raise ValueError("The two checkpoints do not have the same parameters")
    return {k: ((1 - a) * base[k].double() + a * tuned[k].double()).to(tuned[k].dtype)
            if tuned[k].is_floating_point() else tuned[k] for k in base}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", type=Path, default=Path("baselines/50b/final_l3_mix.pt"))
    parser.add_argument("--tuned", type=Path, required=True)
    parser.add_argument("--a", type=float, required=True, help="Weight of the tuned checkpoint, 0 to 1")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if not 0 <= args.a <= 1:
        parser.error("--a must be between 0 and 1")
    if args.out.exists():
        parser.error(f"{args.out} already exists")

    # Only load instructor or self-produced checkpoints: they are pickles.
    tuned = torch.load(args.tuned, map_location="cpu", weights_only=False)
    base_sha256 = sha256_file(args.base)
    if tuned["sft"]["base_checkpoint_sha256"] != base_sha256:
        raise SystemExit(f"{args.tuned} was not trained from {args.base}")
    base = torch.load(args.base, map_location="cpu", weights_only=False)
    tuned["model"] = interpolate(base["model"], tuned["model"], args.a)
    tuned["sft"]["interpolation"] = {"a": args.a, "tuned_checkpoint": str(args.tuned),
                                     "tuned_checkpoint_sha256": sha256_file(args.tuned)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(tuned, args.out)
    print(f"{args.out}: a={args.a}, SHA256 {sha256_file(args.out)}")


if __name__ == "__main__":
    main()
