"""Make a looped checkpoint from a plain one without training, as a reference.

    python experiments/untrained_loop.py --checkpoint runs/e0_sft_s1337/final.pt --out runs/e1_untrained_loop/final.pt

The weights are those of the plain model and the gate is fully open (g = 1), so the
recurrent block is simply repeated. Evaluated at r = 2 and 4 it shows how much of a gain
of the looped model comes from training with the loop. Needs sft/loop_model.py.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sft.loop_model import LoopConfig


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"{args.out} already exists")
    # Only load instructor or self-produced checkpoints: they are pickles.
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if "loop" in state:
        parser.error(f"{args.checkpoint} is already looped")
    loop = LoopConfig()
    state["loop"] = asdict(loop)
    state["model"]["loop_gate"] = torch.full((state["model_config"]["d_model"],), 1 / loop.gain)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, args.out)
    print(f"{args.out}: gate open, g = 1")


if __name__ == "__main__":
    main()
