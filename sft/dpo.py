"""Preference tuning with DPO-Positive on pairs from sft.make_pairs (Part C).

    python -m sft.dpo --pairs-dir data/pairs/e6_pairs --init runs/e3_constraints_s1337/final.pt \\
        --sft-data-dir data/sft/e0_smoltalk --out-dir runs/e6_dpop_s1337

The starting checkpoint is also the reference model. The loss of one pair is

    -log sigmoid(beta * (dc - dr - lambda * max(0, -dc)))

with dc and dr the log-probability ratios, policy over reference, of the
preferred and the other answer, summed over the answer tokens and
<|assistant_end|> (Pal et al., arXiv:2402.13228). With lambda = 0 this is DPO.
The penalty acts only when the preferred answer becomes less likely than under
the reference, which plain DPO allows when the two answers differ by a few
tokens.

The reference log-probabilities are computed once, before training, with the
same batches the training steps use. There is no dropout, so the starting model
and the reference are the same function.

A step is a fixed number of pairs; its loss is the mean over those pairs, split
into microbatches of at most --micro-tokens padded tokens. The run takes minutes,
so there is no resume: an interrupted run is restarted in a fresh directory.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from muon import MuonAdamW
from sft.chat import ChatTokens, render_conversation
from sft.data import ConversationSplit, make_batches
from sft.train import (environment_info, evaluate, git_revision, load_base_model, log, peak_memory_gib,
                       save_atomically, sha256_file)
from train import autocast_context, choose_device, choose_dtype, wsd_lr

CHUNK = 1024  # answer tokens per log-probability chunk; bounds the memory of the logits


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pairs-dir", type=Path, required=True)
    p.add_argument("--init", type=Path, required=True, help="Starting and reference checkpoint")
    p.add_argument("--init-sha256", default=None, help="Expected hash of --init; 'any' skips the check")
    p.add_argument("--sft-data-dir", type=Path, help="Prepared SFT data whose dev loss is tracked")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--beta", type=float, default=0.1)
    p.add_argument("--dpop-lambda", type=float, default=50.0)
    p.add_argument("--pairs-per-step", type=int, default=64)
    p.add_argument("--micro-tokens", type=int, default=16_384,
                   help="Padded tokens per microbatch, counting both answers of every pair")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--max-steps", type=int, help="Stop early, for pilots and smoke tests")
    p.add_argument("--lr", type=float, default=6e-6, help="Peak LR of the AdamW group")
    p.add_argument("--muon-lr", type=float, default=8e-6, help="Peak LR of the Muon group")
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--warmup-frac", type=float, default=0.1)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--device", default="auto")
    p.add_argument("--dtype", choices=["auto", "bf16", "fp32"], default="auto")
    p.add_argument("--attn", choices=["auto", "flash", "sdpa"], default="auto")
    p.add_argument("--grad-checkpointing", action="store_true")
    p.add_argument("--tokenizer-dir", type=Path, default=Path("baselines/validation"))
    args = p.parse_args(argv)
    if args.pairs_per_step < 1 or args.micro_tokens < 2 or args.epochs < 1:
        p.error("--pairs-per-step, --micro-tokens and --epochs must be positive")
    if args.beta <= 0 or args.dpop_lambda < 0:
        p.error("--beta must be positive and --dpop-lambda not negative")
    return args


# ---------------------------------------------------------------- data

def load_pairs_from_records(records: list[dict], tokenizer, tokens: ChatTokens) -> tuple[list[dict], list]:
    """The records and, for each, the token rows (ids, mask) of the preferred and the other answer."""
    rows = [[render_conversation([{"role": "user", "content": pair["prompt"]},
                                  {"role": "assistant", "content": pair[side]}], tokenizer, tokens)
             for side in ("chosen", "rejected")] for pair in records]
    return records, rows


def load_pairs(path: Path, tokenizer, tokens: ChatTokens) -> tuple[list[dict], list]:
    records = [json.loads(line) for line in path.read_text().splitlines()]
    return load_pairs_from_records(records, tokenizer, tokens)


def collate_rows(rows: list[tuple[list[int], list[int]]], pad_id: int = 0):
    """Inputs, next-token targets and loss mask, [B, T], as sft.data.collate does for a split."""
    width = max(len(ids) for ids, _ in rows) - 1
    inputs = torch.full((len(rows), width), pad_id, dtype=torch.long)
    targets = torch.full((len(rows), width), pad_id, dtype=torch.long)
    loss_mask = torch.zeros((len(rows), width), dtype=torch.bool)
    for row, (ids, mask) in enumerate(rows):
        n = len(ids) - 1
        ids = torch.tensor(ids, dtype=torch.long)
        inputs[row, :n] = ids[:-1]
        targets[row, :n] = ids[1:]
        loss_mask[row, :n] = torch.tensor(mask[1:], dtype=torch.bool)
    return inputs, targets, loss_mask


def pair_length(pair_rows) -> int:
    return max(len(ids) for ids, _ in pair_rows) - 1


def plan_steps(pair_rows: list, pairs_per_step: int, micro_tokens: int, epochs: int, seed: int):
    """Steps as lists of microbatches, each a list of pair indices; fixed by the seed."""
    steps = []
    for epoch in range(epochs):
        order = np.random.default_rng(seed + epoch).permutation(len(pair_rows)).tolist()
        for start in range(0, len(order) - pairs_per_step + 1, pairs_per_step):
            chunk = sorted(order[start:start + pairs_per_step], key=lambda i: pair_length(pair_rows[i]))
            micro, longest, step = [], 0, []
            for index in chunk:
                width = pair_length(pair_rows[index])
                if width * 2 > micro_tokens:
                    raise ValueError("A pair is longer than the microbatch token budget")
                if micro and 2 * (len(micro) + 1) * max(longest, width) > micro_tokens:
                    step.append(micro)
                    micro, longest = [], 0
                micro.append(index)
                longest = max(longest, width)
            step.append(micro)
            steps.append(step)
    return steps


def eval_batches(pair_rows: list, micro_tokens: int) -> list[list[int]]:
    """Microbatches over every pair, shortest first, for scoring."""
    order = sorted(range(len(pair_rows)), key=lambda i: pair_length(pair_rows[i]))
    batches, micro, longest = [], [], 0
    for index in order:
        width = pair_length(pair_rows[index])
        if micro and 2 * (len(micro) + 1) * max(longest, width) > micro_tokens:
            batches.append(micro)
            micro, longest = [], 0
        micro.append(index)
        longest = max(longest, width)
    if micro:
        batches.append(micro)
    return batches


# ---------------------------------------------------------------- log-probabilities and loss

def _token_logprobs(hidden: torch.Tensor, weight: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    logits = F.linear(hidden, weight).float()
    return -F.cross_entropy(logits, targets, reduction="none")


def sequence_logprobs(model, inputs, targets, loss_mask) -> torch.Tensor:
    """Sum of log p(target) over the masked positions of each row, [B], in float32.

    The logits are those of the model's own loss (hidden states times the tied
    embedding, no bias). They are computed in chunks and, when gradients are
    needed, recomputed in the backward pass, so the full [tokens, vocab] matrix
    is never kept.
    """
    hidden = model._decoder(inputs)
    keep = loss_mask.reshape(-1)
    rows = torch.arange(inputs.size(0), device=inputs.device).repeat_interleave(inputs.size(1))[keep]
    flat_hidden = hidden.reshape(-1, hidden.size(-1))[keep]
    flat_targets = targets.reshape(-1)[keep]
    weight = model.token_embedding.weight
    parts = []
    for start in range(0, flat_targets.numel(), CHUNK):
        h, t = flat_hidden[start:start + CHUNK], flat_targets[start:start + CHUNK]
        if torch.is_grad_enabled():
            parts.append(checkpoint(_token_logprobs, h, weight, t, use_reentrant=False))
        else:
            parts.append(_token_logprobs(h, weight, t))
    token_lp = torch.cat(parts) if parts else flat_hidden.new_zeros(0, dtype=torch.float32)
    out = torch.zeros(inputs.size(0), dtype=torch.float32, device=inputs.device)
    return out.index_add(0, rows, token_lp)


def dpop_loss(policy_c, policy_r, ref_c, ref_r, beta: float, lam: float):
    """Per-pair loss and the two log-ratios (DPO-Positive; lam = 0 gives DPO)."""
    dc, dr = policy_c - ref_c, policy_r - ref_r
    penalty = torch.clamp(-dc, min=0.0)
    loss = -F.logsigmoid(beta * (dc - dr - lam * penalty))
    return loss, dc, dr, penalty


def pair_logprobs(model, pair_rows, indices, device, dtype):
    """Log-probabilities of the preferred and the other answer for the pairs in `indices`."""
    rows = [pair_rows[i][0] for i in indices] + [pair_rows[i][1] for i in indices]
    inputs, targets, loss_mask = (t.to(device) for t in collate_rows(rows))
    with autocast_context(device, dtype):
        both = sequence_logprobs(model, inputs, targets, loss_mask)
    return both[:len(indices)], both[len(indices):], int(loss_mask.sum()), inputs.numel()


@torch.no_grad()
def reference_logprobs(model, pair_rows, batches, device, dtype) -> torch.Tensor:
    was_training = model.training
    model.eval()
    ref = torch.zeros(len(pair_rows), 2, dtype=torch.float64)
    for indices in batches:
        lp_c, lp_r, _, _ = pair_logprobs(model, pair_rows, indices, device, dtype)
        ref[indices, 0] = lp_c.double().cpu()
        ref[indices, 1] = lp_r.double().cpu()
    model.train(was_training)
    return ref


@torch.no_grad()
def score_pairs(model, pair_rows, records, ref, batches, device, dtype, beta, lam) -> dict:
    """Preference accuracy and margins over a set of pairs, overall and by shape and kind."""
    was_training = model.training
    model.eval()
    dc = torch.zeros(len(pair_rows), dtype=torch.float64)
    dr = torch.zeros(len(pair_rows), dtype=torch.float64)
    for indices in batches:
        lp_c, lp_r, _, _ = pair_logprobs(model, pair_rows, indices, device, dtype)
        dc[indices] = lp_c.double().cpu() - ref[indices, 0]
        dr[indices] = lp_r.double().cpu() - ref[indices, 1]
    model.train(was_training)
    correct = (dc > dr).double()
    loss = -F.logsigmoid(beta * (dc - dr - lam * torch.clamp(-dc, min=0.0)))

    def group(mask):
        mask = torch.tensor(mask, dtype=torch.bool)
        if not mask.any():
            return None
        return {"pairs": int(mask.sum()), "accuracy": float(correct[mask].mean()),
                "margin": float((dc - dr)[mask].mean()), "chosen_logratio": float(dc[mask].mean())}

    shapes = sorted({r["shape"] for r in records})
    kinds = sorted({r["kind"] for r in records})
    return {
        "loss": float(loss.mean()), **group([True] * len(records)),
        "not_symmetric": group([r["shape"] != "symmetric" for r in records]),
        "by_shape": {s: group([r["shape"] == s for r in records]) for s in shapes},
        "by_kind": {k: group([r["kind"] == k and r["shape"] != "symmetric" for r in records]) for k in kinds},
    }


# ---------------------------------------------------------------- run

def main(argv=None):
    args = parse_args(argv)
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise SystemExit(f"{args.out_dir} is not empty; every run needs a fresh directory")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = choose_device(args.device)
    dtype = choose_dtype(args.dtype, device)

    from tokenizer_utils import load_fixed_nanochat_tokenizer
    tokenizer, _ = load_fixed_nanochat_tokenizer(args.tokenizer_dir)
    tokens = ChatTokens.from_tokenizer(tokenizer)
    pairs_manifest = args.pairs_dir / "manifest.json"
    train_records, train_rows = load_pairs(args.pairs_dir / "train.jsonl", tokenizer, tokens)
    dev_records, dev_rows = load_pairs(args.pairs_dir / "dev.jsonl", tokenizer, tokens)

    init_sha256 = sha256_file(args.init)
    if args.init_sha256 not in (None, "any") and init_sha256 != args.init_sha256:
        raise SystemExit(f"{args.init} has SHA256 {init_sha256}, expected {args.init_sha256}")
    # Only load instructor or self-produced checkpoints: they are pickles.
    init_state = torch.load(args.init, map_location="cpu", weights_only=False)
    model = load_base_model(args.init, "any", args.attn, args.grad_checkpointing)
    model.to(device).train()
    optimizer = MuonAdamW(model, lr=args.lr, muon_lr=args.muon_lr, weight_decay=args.weight_decay,
                          betas=(0.9, 0.95))

    steps = plan_steps(train_rows, args.pairs_per_step, args.micro_tokens, args.epochs, args.seed)
    if args.max_steps is not None:
        steps = steps[:args.max_steps]
    total_steps = len(steps)
    warmup_steps = max(1, round(args.warmup_frac * total_steps))
    dev_batches = eval_batches(dev_rows, args.micro_tokens)

    sft_dev = None
    if args.sft_data_dir is not None:
        sft_dev = ConversationSplit(args.sft_data_dir, "dev")
        sft_dev_batches = make_batches(sft_dev.lengths, 16_384, seed=0)

    run = {
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "init_checkpoint_sha256": init_sha256,
        "base_checkpoint_sha256": init_state.get("sft", {}).get("base_checkpoint_sha256"),
        "pairs_manifest_sha256": sha256_file(pairs_manifest) if pairs_manifest.exists() else None,
        "pairs": {"train": len(train_rows), "dev": len(dev_rows)},
        "model_config": asdict(model.cfg),
        "parameters": {"total": sum(p.numel() for p in model.parameters())},
        "schedule": {"total_steps": total_steps, "warmup_steps": warmup_steps,
                     "pairs_per_step": args.pairs_per_step,
                     "micro_batches": sum(len(step) for step in steps)},
        "source": git_revision(),
        "environment": environment_info(device, dtype),
    }
    (args.out_dir / "run.json").write_text(json.dumps(run, indent=2) + "\n")
    print(f"{len(train_rows):,} train pairs, {len(dev_rows):,} dev pairs; {total_steps} steps "
          f"of {args.pairs_per_step} pairs (warmup {warmup_steps})")

    started = time.time()
    train_ref = torch.zeros(len(train_rows), 2, dtype=torch.float64)
    ref = reference_logprobs(model, train_rows, [m for step in steps for m in step], device, dtype)
    used = sorted({i for step in steps for m in step for i in m})
    train_ref[used] = ref[used]
    dev_ref = reference_logprobs(model, dev_rows, dev_batches, device, dtype)
    reference_seconds = time.time() - started
    first = score_pairs(model, dev_rows, dev_records, dev_ref, dev_batches, device, dtype,
                        args.beta, args.dpop_lambda)
    start_sft_dev = evaluate(model, sft_dev, sft_dev_batches, device, dtype) if sft_dev else None
    log(args.out_dir, "dev", step=0, pairs=first, sft_dev_loss=start_sft_dev)
    print(f"step 0 | dev pairs loss {first['loss']:.4f} acc {first['accuracy']:.3f} | "
          f"reference pass {reference_seconds:.0f}s")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    seen = {"pairs": 0, "answer_tokens": 0, "padded_tokens": 0}
    last_dev = first
    for step_index, step in enumerate(steps):
        factor = wsd_lr(step_index, total_steps, warmup_steps, 1.0, warmup_steps)
        for group in optimizer.param_groups:
            group["lr"] = group["initial_lr"] * factor
        n_pairs = sum(len(m) for m in step)
        totals = {"loss": 0.0, "correct": 0.0, "margin": 0.0, "dc": 0.0, "dr": 0.0, "penalised": 0.0}
        for micro in step:
            lp_c, lp_r, answer_tokens, padded = pair_logprobs(model, train_rows, micro, device, dtype)
            ref_c = train_ref[micro, 0].to(device=device, dtype=torch.float32)
            ref_r = train_ref[micro, 1].to(device=device, dtype=torch.float32)
            loss, dc, dr, penalty = dpop_loss(lp_c, lp_r, ref_c, ref_r, args.beta, args.dpop_lambda)
            (loss.sum() / n_pairs).backward()
            totals["loss"] += float(loss.detach().sum())
            totals["correct"] += float((dc > dr).float().sum())
            totals["margin"] += float((dc - dr).detach().sum())
            totals["dc"] += float(dc.detach().sum())
            totals["dr"] += float(dr.detach().sum())
            totals["penalised"] += float((penalty > 0).float().sum())
            seen["pairs"] += len(micro)
            seen["answer_tokens"] += answer_tokens
            seen["padded_tokens"] += padded
        step_loss = totals["loss"] / n_pairs
        if not math.isfinite(step_loss):
            raise SystemExit(f"Non-finite loss at step {step_index + 1}; weights were not updated")
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        done = step_index + 1
        if done % args.log_every == 0 or done == total_steps:
            elapsed = time.time() - started
            memory = peak_memory_gib(device)
            values = {k: v / n_pairs for k, v in totals.items()}
            log(args.out_dir, "train", step=done, lr_factor=factor, grad_norm=float(grad_norm),
                elapsed_seconds=elapsed, **values, **memory, **seen)
            print(f"step {done}/{total_steps} | loss {values['loss']:.4f} | acc {values['correct']:.3f} | "
                  f"margin {values['margin']:.3f} | chosen {values['dc']:+.3f} | "
                  f"lr x{factor:.3f} | grad {float(grad_norm):.2f}")
        if done % args.eval_every == 0 or done == total_steps:
            last_dev = score_pairs(model, dev_rows, dev_records, dev_ref, dev_batches, device, dtype,
                                   args.beta, args.dpop_lambda)
            log(args.out_dir, "dev", step=done, pairs=last_dev)
            print(f"step {done} | dev pairs loss {last_dev['loss']:.4f} acc {last_dev['accuracy']:.3f} "
                  f"(not symmetric {last_dev['not_symmetric']['accuracy']:.3f})")

    end_sft_dev = evaluate(model, sft_dev, sft_dev_batches, device, dtype) if sft_dev else None
    log(args.out_dir, "dev", step=total_steps, sft_dev_loss=end_sft_dev)
    dpo = {**run, "steps": total_steps, "pairs_seen": seen, "final_dev_pairs": last_dev,
           "start_dev_pairs": first, "sft_dev_loss": {"start": start_sft_dev, "end": end_sft_dev}}
    checkpoint_out = {
        "model": model.state_dict(),
        "model_config": asdict(model.cfg),
        # Lineage of the SFT stage, as the evaluators read it; this stage is under "dpo".
        "step": init_state.get("step"),
        "sft": init_state.get("sft", {}),
        "dpo": dpo,
    }
    path = args.out_dir / "final.pt"
    save_atomically(checkpoint_out, path)
    summary = {"final_dev_pairs": last_dev, "start_dev_pairs": first,
               "no_information": last_dev["not_symmetric"]["accuracy"] < 0.75,
               "sft_dev_loss": {"start": start_sft_dev, "end": end_sft_dev},
               "pairs_seen": seen, "checkpoint": str(path), "checkpoint_sha256": sha256_file(path),
               "elapsed_seconds": time.time() - started, "reference_seconds": reference_seconds,
               **peak_memory_gib(device)}
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("final_dev_pairs", "start_dev_pairs")},
                     indent=2))


if __name__ == "__main__":
    main()
