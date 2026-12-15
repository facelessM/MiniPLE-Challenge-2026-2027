"""Frozen L2 validation loss for base and fine-tuned checkpoints.

    python -m sft.evaluate_l2 --checkpoint runs/e0_sft_s1337/final.pt --out runs/e0_sft_s1337/l2.json

The measurement is the course one, unchanged: the frozen tokenizer and
val_l2.bin are checked by scripts/evaluate_loss.validation_files, and the loss
is train.evaluate over the first 128 x 2048 targets (full vocabulary, plain
next-token CE, no chat format). It measures what fine-tuning costs the model on
ordinary web text.

scripts/evaluate_loss.py itself needs a pretraining schedule in the checkpoint
to report training tokens, which an SFT checkpoint does not have; we do not
invent one. This script reports each checkpoint's own lineage instead: the
pretraining tokens of a course checkpoint, or the base hash and the SFT tokens
of ours. The default batch of 20 sequences matches the course reference
evaluation (baselines/3b/validation.json); always compare numbers measured with
the same batch size, precision and backends, which the report records.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import evaluate_loss
from sft.loop_model import build_model
from train import MemmapTokenLoader, choose_device, choose_dtype, evaluate, sha256_file


def lineage(state: dict) -> dict:
    """What the checkpoint was trained on, from the fields it actually has."""
    if "sft" in state:
        sft = state["sft"]
        return {"kind": "sft", "base_checkpoint_sha256": sft.get("base_checkpoint_sha256"),
                "sft_steps": int(state["step"]), "sft_tokens_seen": sft.get("tokens_seen"),
                "sft_source": sft.get("source"),
                # Part C checkpoints: a preference stage on top of the SFT one, or a merge of the two
                "dpo": {k: state["dpo"].get(k) for k in ("init_checkpoint_sha256", "steps", "pairs_seen")}
                if "dpo" in state else None,
                "merge": state.get("merge")}
    if "schedule" in state:
        completed = int(state["step"]) + 1  # same rule as scripts/evaluate_loss.py
        return {"kind": "pretraining", "step": completed,
                "pretraining_tokens": completed * int(state["schedule"]["tokens_per_step"])}
    return {"kind": "unknown", "step": state.get("step")}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("baselines/validation"))
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", choices=["auto", "bf16", "fp16", "fp32"], default="auto")
    parser.add_argument("--recurrence", type=int, help="Passes of a looped checkpoint (default 1)")
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    sequences, seq_len = evaluate_loss.SEQUENCES, evaluate_loss.SEQ_LEN
    val_path, val_sha = evaluate_loss.validation_files(args.data_dir)
    device = choose_device(args.device)
    dtype = choose_dtype(args.dtype, device)
    if device.type == "cpu" and dtype != torch.float32:
        parser.error("CPU evaluation supports --dtype auto or fp32")
    torch.set_float32_matmul_precision("high")
    # Only load instructor or self-produced checkpoints: they are pickles.
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = build_model(state, attn="flash" if device.type == "cuda" else "sdpa",
                        recurrence=args.recurrence)
    cfg = model.cfg
    if cfg.vocab_size != 32768 or cfg.max_seq_len != seq_len:
        raise ValueError("Course scoring requires vocabulary 32768 and context 2048")
    cfg.loss_backend = "liger" if device.type == "cuda" else "chunked"
    origin = lineage(state)
    del state
    model.to(device).eval()

    batch_size = min(args.batch_size, sequences)
    loader = MemmapTokenLoader(val_path, batch_size, seq_len, device, seed=1387)
    loss = evaluate(model, loader, sequences, device, dtype)
    if not math.isfinite(loss):
        raise ValueError("Non-finite validation loss")
    report = {
        "checkpoint": str(args.checkpoint), "checkpoint_sha256": sha256_file(args.checkpoint),
        "lineage": origin, "loss": loss, "perplexity": math.exp(loss), "full_vocabulary": True,
        "sequences": sequences, "sequence_length": seq_len, "validation_tokens": sequences * seq_len,
        "validation_sha256": val_sha, "tokenizer_sha256": evaluate_loss.TOKENIZER_SHA256,
        "batch_size": batch_size, "device": str(device), "dtype": str(dtype),
        "torch_version": torch.__version__, "attention_backend": cfg.attn_backend,
        "loss_backend": cfg.loss_backend, "recurrence": getattr(model, "recurrence", None),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    main()
