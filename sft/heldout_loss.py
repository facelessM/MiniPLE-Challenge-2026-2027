"""Held-out assistant-token loss of a checkpoint on the dev or test split.

    python -m sft.heldout_loss --checkpoint runs/e0_sft_s1337/final.pt \
        --data-dir data/sft/e0_smoltalk --split dev --out runs/e0_sft_s1337/heldout_dev.json

The loss is the one sft.train logs: full-vocabulary next-token CE over the
assistant tokens the loss mask selects, averaged over tokens (a long answer
weighs as many tokens, not as one example). Besides the mean, every
conversation's summed loss and token count go to <out>_conversations.jsonl,
keyed by the conversation hash from index.jsonl, so two checkpoints can be
compared conversation by conversation (sft.compare loss).

Dev is for decisions. Test is scored at the end, for the final report: an
existing test result is never overwritten.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model import MiniPLE
from sft.loop_model import build_model
from sft.data import ConversationSplit, collate, make_batches
from train import autocast_context, choose_device, choose_dtype, sha256_file


def per_token_losses(model: MiniPLE, inputs, targets, loss_mask, chunk: int = 2048):
    """CE of every selected position, in row-major order, and the row it belongs to."""
    hidden = model._decoder(inputs)
    flat_hidden = hidden[loss_mask]
    flat_targets = targets[loss_mask]
    rows = loss_mask.nonzero(as_tuple=True)[0]
    weight = model.token_embedding.weight
    losses = [
        F.cross_entropy(F.linear(flat_hidden[start:start + chunk], weight).float(),
                        flat_targets[start:start + chunk], reduction="none")
        for start in range(0, len(flat_targets), chunk)
    ]
    return (torch.cat(losses) if losses else hidden.new_zeros(0, dtype=torch.float32)), rows


@torch.no_grad()
def conversation_losses(model, split: ConversationSplit, batch_tokens: int, device, dtype):
    """Summed assistant loss and assistant-token count of every conversation, by index."""
    model.eval()
    sums = torch.zeros(len(split), dtype=torch.float64)
    counts = torch.zeros(len(split), dtype=torch.long)
    for indices in make_batches(split.lengths, batch_tokens, seed=0):
        inputs, targets, loss_mask = (t.to(device) for t in collate(split, indices))
        with autocast_context(device, dtype):
            losses, rows = per_token_losses(model, inputs, targets, loss_mask)
        index = torch.tensor(indices, dtype=torch.long)[rows.cpu()]
        sums.index_add_(0, index, losses.double().cpu())
        counts.index_add_(0, index, torch.ones_like(index))
    return sums, counts


def split_keys(data_dir: Path, split: str, n: int) -> list[str]:
    """Conversation hashes in split order (prepare writes index.jsonl in that order)."""
    path = data_dir / "index.jsonl"
    if not path.exists():
        return [str(i) for i in range(n)]
    keys = [row["key"] for row in map(json.loads, path.read_text().splitlines()) if row["split"] == split]
    if len(keys) != n:
        raise SystemExit(f"index.jsonl lists {len(keys)} {split} conversations, the split has {n}")
    return keys


def load_model(checkpoint: Path, device, recurrence: int | None = None) -> tuple[MiniPLE, str]:
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = build_model(state, attn="flash" if device.type == "cuda" else "sdpa",
                        recurrence=recurrence)
    base = state.get("sft", {}).get("base_checkpoint_sha256")
    return model.to(device).eval(), base


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--split", choices=("dev", "test"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch-tokens", type=int, default=16_384,
                        help="Padded tokens per batch; changes speed, not the result beyond rounding")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", choices=["auto", "bf16", "fp32"], default="auto")
    parser.add_argument("--recurrence", type=int, help="Passes of a looped checkpoint (default 1)")
    args = parser.parse_args(argv)
    if args.split == "test" and args.out.exists():
        parser.error(f"{args.out} exists; the test split is scored at the end and never overwritten")

    device = choose_device(args.device)
    dtype = choose_dtype(args.dtype, device)
    split = ConversationSplit(args.data_dir, args.split)
    keys = split_keys(args.data_dir, args.split, len(split))
    model, base_sha = load_model(args.checkpoint, device, args.recurrence)
    sums, counts = conversation_losses(model, split, args.batch_tokens, device, dtype)
    tokens = int(counts.sum())
    loss = float(sums.sum()) / tokens
    if not math.isfinite(loss):
        raise SystemExit("Non-finite held-out loss")

    manifest_path = args.data_dir / "manifest.json"
    report = {
        "checkpoint": str(args.checkpoint), "checkpoint_sha256": sha256_file(args.checkpoint),
        "base_checkpoint_sha256": base_sha, "split": args.split,
        "data_manifest_sha256": sha256_file(manifest_path) if manifest_path.exists() else None,
        "recurrence": getattr(model, "recurrence", None),
        "conversations": len(split), "assistant_tokens": tokens,
        "loss": loss, "perplexity": math.exp(loss),
        "batch_tokens": args.batch_tokens, "device": str(device), "dtype": str(dtype),
        "torch_version": torch.__version__,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    with args.out.with_name(args.out.stem + "_conversations.jsonl").open("w") as handle:
        for key, total, count in zip(keys, sums.tolist(), counts.tolist()):
            handle.write(json.dumps({"key": key, "loss_sum": total, "tokens": count}) + "\n")
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    main()
