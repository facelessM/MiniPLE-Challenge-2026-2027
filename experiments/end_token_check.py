"""Does a checkpoint predict <|assistant_end|> where a dev answer ends? (plan 1B)

    python experiments/end_token_check.py --checkpoint runs/e0_pilot/final.pt \
        --data-dir data/sft/e0_smoltalk --out runs/checks/end_token_pilot.json

The rows of the eight unused special tokens are almost identical in the 50B
output matrix, so a model can know that the answer is over and still pick the
wrong one of the eight. Teacher forcing on the dev split, no generation.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sft.chat import ChatTokens
from sft.data import ConversationSplit, collate, make_batches
from sft.heldout_loss import load_model
from tokenizer_utils import load_fixed_nanochat_tokenizer
from train import autocast_context, choose_device, choose_dtype, sha256_file


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tokenizer-dir", type=Path, default=Path("baselines/validation"))
    args = parser.parse_args()

    tokenizer, _ = load_fixed_nanochat_tokenizer(args.tokenizer_dir)
    tokens = ChatTokens.from_tokenizer(tokenizer)
    unused = [i for i in sorted(tokenizer.get_added_tokens_decoder()) if i != tokens.bos]
    device = choose_device("auto")
    dtype = choose_dtype("auto", device)
    model, _ = load_model(args.checkpoint, device)
    split = ConversationSplit(args.data_dir, "dev")

    ends = {"count": 0, "loss": 0.0, "top1_is_assistant_end": 0, "top1_is_another_special": 0,
            "probability_assistant_end": 0.0, "probability_all_eight": 0.0}
    others = {"count": 0, "top1_is_any_special": 0}
    for indices in make_batches(split.lengths, 16_384, seed=0):
        inputs, targets, mask = (t.to(device) for t in collate(split, indices))
        with autocast_context(device, dtype):
            hidden = model._decoder(inputs)[mask]
        targets = targets[mask]
        for h, y in zip(hidden.split(2048), targets.split(2048)):
            with autocast_context(device, dtype):
                logits = F.linear(h, model.token_embedding.weight)
            logits = logits.float()
            top = logits.argmax(dim=-1)
            special = torch.isin(top, torch.tensor(unused, device=device))
            end = y == tokens.assistant_end
            probs = logits[end].softmax(dim=-1)
            ends["count"] += int(end.sum())
            ends["loss"] += float(F.cross_entropy(logits[end], y[end], reduction="sum"))
            ends["top1_is_assistant_end"] += int((top[end] == tokens.assistant_end).sum())
            ends["top1_is_another_special"] += int((special[end] & (top[end] != tokens.assistant_end)).sum())
            ends["probability_assistant_end"] += float(probs[:, tokens.assistant_end].sum())
            ends["probability_all_eight"] += float(probs[:, unused].sum())
            others["count"] += int((~end).sum())
            others["top1_is_any_special"] += int(special[~end].sum())

    report = {"checkpoint": str(args.checkpoint), "checkpoint_sha256": sha256_file(args.checkpoint),
              "answer_ends": {"count": ends["count"],
                              **{k: v / ends["count"] for k, v in ends.items() if k != "count"}},
              "other_assistant_positions": {"count": others["count"],
                                            "top1_is_any_special": others["top1_is_any_special"] / others["count"]}}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
