"""Supervised fine-tuning of a MiniPLE checkpoint on prepared conversations.

    python -m sft.train --data-dir data/sft/e0_smoltalk --out-dir runs/e0_sft_s1337

Only model weights are taken from the base checkpoint. The optimizer and the
learning-rate schedule start fresh, as the Track E brief requires.

The loss of an optimizer step is the mean over every assistant token in that
step, however the tokens are spread over microbatches. A long answer counts
as many tokens, not as one example.

Every --save-every steps the full training state goes to <out-dir>/latest.pt.
With --resume the same command continues from it after an interruption, starts
normally in an empty directory, and does nothing if the run is already complete.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model import MiniPLE, MiniPLEConfig
from muon import MuonAdamW
from sft.data import ConversationSplit, collate, make_batches
from train import autocast_context, choose_device, choose_dtype, wsd_lr

BASE_50B_SHA256 = "957249a427b31e4237063cdc70d789551da6971c3da106a27a8c623d043a7898"


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--base-checkpoint", type=Path, default=Path("baselines/50b/final_l3_mix.pt"))
    p.add_argument("--base-sha256", default=BASE_50B_SHA256,
                   help="Expected checkpoint hash; 'any' skips the check (tests only)")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--max-steps", type=int, help="Stop early, for pilots and smoke tests")
    p.add_argument("--micro-tokens", type=int, default=16_384,
                   help="Padded tokens per microbatch (rows x longest row)")
    p.add_argument("--accum", type=int, default=4, help="Microbatches per optimizer step")
    p.add_argument("--lr", type=float, default=6e-5, help="Peak LR of the AdamW group")
    p.add_argument("--muon-lr", type=float, default=8e-5, help="Peak LR of the Muon group")
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--warmup-frac", type=float, default=0.03)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--eval-every", type=int, default=100, help="Optimizer steps between dev evaluations")
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--save-every", type=int, default=100,
                   help="Optimizer steps between saves of latest.pt; 0 disables them")
    p.add_argument("--resume", action="store_true",
                   help="Continue from <out-dir>/latest.pt if the run was interrupted")
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--device", default="auto")
    p.add_argument("--dtype", choices=["auto", "bf16", "fp32"], default="auto")
    p.add_argument("--attn", choices=["auto", "flash", "sdpa"], default="auto")
    p.add_argument("--grad-checkpointing", action="store_true")
    args = p.parse_args(argv)
    if args.micro_tokens < 2 or args.accum < 1 or args.epochs < 1:
        p.error("--micro-tokens, --accum and --epochs must be positive")
    if args.save_every < 0:
        p.error("--save-every must be zero or positive")
    return args


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def git_revision() -> dict:
    root = Path(__file__).resolve().parents[1]
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True,
                                text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=root, capture_output=True,
                                    text=True, check=True).stdout.strip())
        return {"commit": commit, "dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def package_version(*names: str) -> str | None:
    """Installed version of the first distribution found, without importing it."""
    for name in names:
        try:
            return importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    return None


def gpu_details(device: torch.device) -> dict:
    """GPU identity and driver (PROTOCOL.md, Timing and hardware). Empty off CUDA."""
    if device.type != "cuda":
        return {}
    props = torch.cuda.get_device_properties(device)
    uuid = getattr(props, "uuid", None)
    uuid = f"GPU-{uuid}" if uuid is not None else None
    driver = None
    try:
        query = ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]
        if uuid is not None:
            query += ["-i", uuid]
        driver = subprocess.run(query, capture_output=True, text=True,
                                check=True).stdout.strip().splitlines()[0]
    except (OSError, subprocess.CalledProcessError, IndexError):
        pass
    return {"gpu_name": props.name, "gpu_uuid": uuid, "driver": driver,
            "gpu_total_gib": props.total_memory / 2**30,
            "free_gib_at_start": torch.cuda.mem_get_info(device)[0] / 2**30}


def environment_info(device: torch.device, dtype) -> dict:
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
        "flash_attn": package_version("flash-attn", "flash_attn"),
        "liger_kernel": package_version("liger-kernel", "liger_kernel"),
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        **gpu_details(device),
        "dtype": str(dtype),
        "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
        "compile": False,  # sft.train never calls torch.compile
        "torch_threads": torch.get_num_threads(),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }


def peak_memory_gib(device: torch.device) -> dict:
    if device.type != "cuda":
        return {"peak_allocated_gib": 0.0, "peak_reserved_gib": 0.0}
    return {"peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 2**30,
            "peak_reserved_gib": torch.cuda.max_memory_reserved(device) / 2**30}


def load_base_model(path: Path, expected_sha256: str, attn: str, grad_checkpointing: bool):
    if expected_sha256 != "any":
        actual = sha256_file(path)
        if actual != expected_sha256:
            raise SystemExit(f"{path} has SHA256 {actual}, expected {expected_sha256}")
    state = torch.load(path, map_location="cpu", weights_only=False)
    cfg = MiniPLEConfig.from_checkpoint(state["model_config"])
    cfg.attn_backend = attn
    cfg.gradient_checkpointing = grad_checkpointing
    model = MiniPLE(cfg)
    model.load_state_dict(state["model"], strict=True)
    return model


def assistant_loss(model: MiniPLE, inputs, targets, loss_mask) -> torch.Tensor:
    """Mean next-token cross-entropy over the positions the mask selects."""
    hidden = model._decoder(inputs)
    keep = loss_mask.reshape(-1)
    flat_hidden = hidden.reshape(-1, model.cfg.d_model)[keep]
    return model._linear_ce(flat_hidden, targets.reshape(-1)[keep])


@torch.no_grad()
def evaluate(model, split, batches, device, dtype) -> float:
    """Token-weighted mean assistant loss over the whole split."""
    was_training = model.training
    model.eval()
    total, count = 0.0, 0
    for indices in batches:
        inputs, targets, loss_mask = (t.to(device) for t in collate(split, indices))
        n = int(loss_mask.sum())
        if n == 0:
            continue
        with autocast_context(device, dtype):
            total += float(assistant_loss(model, inputs, targets, loss_mask)) * n
        count += n
    model.train(was_training)
    return total / count


def log(out_dir: Path, event: str, **values) -> None:
    with (out_dir / "metrics.jsonl").open("a") as handle:
        handle.write(json.dumps({"event": event, "time": time.time(), **values}) + "\n")


def save_atomically(payload: dict, path: Path) -> None:
    """An interruption while writing leaves the previous file intact."""
    temporary = path.with_suffix(".pt.tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def check_same_run(saved: dict, current: dict) -> None:
    """Refuse to continue a run whose settings, data or batch schedule changed."""
    # These two do not affect the weights.
    ignored = {"resume", "save_every"}
    old = {k: v for k, v in saved["args"].items() if k not in ignored}
    new = {k: v for k, v in current["args"].items() if k not in ignored}
    changed = sorted(k for k in old.keys() | new.keys() if old.get(k) != new.get(k))
    changed += [k for k in ("data_manifest_sha256", "model_config", "schedule") if saved[k] != current[k]]
    if changed:
        raise SystemExit(f"Cannot resume, these differ from the interrupted run: {', '.join(changed)}")


def last_logged_step(out_dir: Path) -> dict:
    """Last training record before the interruption; a half-written line is skipped."""
    last = {"step": 0, "elapsed_seconds": 0.0}
    for line in (out_dir / "metrics.jsonl").read_text().splitlines():
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if record["event"] == "train":
            last = record
    return last


def main(argv=None):
    args = parse_args(argv)
    latest = args.out_dir / "latest.pt"
    resuming = args.resume and latest.exists()
    if args.resume and (args.out_dir / "summary.json").exists():
        print(f"{args.out_dir} is already complete; nothing to resume")
        return
    if not resuming and args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise SystemExit(f"{args.out_dir} is not empty and has no latest.pt to resume; "
                         "every run needs a fresh directory" if args.resume else
                         f"{args.out_dir} is not empty; every run needs a fresh directory")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = choose_device(args.device)
    dtype = choose_dtype(args.dtype, device)

    manifest_path = args.data_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    train_split = ConversationSplit(args.data_dir, "train")
    dev_split = ConversationSplit(args.data_dir, "dev")

    model = load_base_model(args.base_checkpoint, args.base_sha256, args.attn, args.grad_checkpointing)
    model.to(device).train()
    optimizer = MuonAdamW(model, lr=args.lr, muon_lr=args.muon_lr, weight_decay=args.weight_decay,
                          betas=(0.9, 0.95))

    epoch_batches = [make_batches(train_split.lengths, args.micro_tokens, args.seed + epoch)
                     for epoch in range(args.epochs)]
    micro_batches = [batch for epoch in epoch_batches for batch in epoch]
    total_steps = math.ceil(len(micro_batches) / args.accum)
    if args.max_steps is not None:
        total_steps = min(total_steps, args.max_steps)
    warmup_steps = max(1, round(args.warmup_frac * total_steps))
    dev_batches = make_batches(dev_split.lengths, args.micro_tokens, seed=0)

    run = {
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "base_checkpoint_sha256": args.base_sha256,
        "data_manifest_sha256": sha256_file(manifest_path) if manifest_path.exists() else None,
        "data": {k: manifest.get(k) for k in ("train", "dev", "test", "dataset_revision",
                                              "leak_check_revision")},
        "model_config": asdict(model.cfg),
        "parameters": {"total": sum(p.numel() for p in model.parameters()),
                       "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad)},
        "schedule": {"total_steps": total_steps, "warmup_steps": warmup_steps,
                     "micro_batches": len(micro_batches), "accum": args.accum},
        "source": git_revision(),
        "environment": environment_info(device, dtype),
    }
    print(f"{run['parameters']['trainable']:,} trainable parameters; {total_steps} steps "
          f"({len(micro_batches)} microbatches, warmup {warmup_steps})")

    if resuming:
        state = torch.load(latest, map_location="cpu", weights_only=False)
        check_same_run(state["run"], run)
        model.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        first_step, seen, base_dev = state["step"], state["seen"], state["base_dev_loss"]
        # Steps after the save ran twice: their compute is part of the run's cost
        # (PROTOCOL.md). The log is periodic, so both lost amounts are lower bounds.
        last = last_logged_step(args.out_dir)
        resumes = state["resumes"] + [{
            "from_step": first_step,
            "replayed_steps": max(0, last["step"] - first_step),
            "lost_seconds": max(0.0, last["elapsed_seconds"] - state["elapsed_seconds"]),
            "source": run["source"], "environment": run["environment"]}]
        log(args.out_dir, "resume", **resumes[-1])
        print(f"resumed at step {first_step}/{total_steps}")
        run = state["run"]
        started = time.time() - state["elapsed_seconds"]
        del state
    else:
        (args.out_dir / "run.json").write_text(json.dumps(run, indent=2) + "\n")
        base_dev = evaluate(model, dev_split, dev_batches, device, dtype)
        log(args.out_dir, "dev", step=0, dev_loss=base_dev)
        print(f"step 0 | dev loss {base_dev:.4f} (base model)")
        seen = {"input_tokens": 0, "assistant_tokens": 0, "padded_tokens": 0, "conversations": 0}
        first_step, resumes = 0, []
        started = time.time()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for step in range(first_step, total_steps):
        factor = wsd_lr(step, total_steps, warmup_steps, 1.0, warmup_steps)
        for group in optimizer.param_groups:
            group["lr"] = group["initial_lr"] * factor

        step_indices = micro_batches[step * args.accum:(step + 1) * args.accum]
        step_batches = [collate(train_split, indices) for indices in step_indices]
        step_targets = sum(int(mask.sum()) for _, _, mask in step_batches)
        step_loss = 0.0
        for indices, (inputs, targets, loss_mask) in zip(step_indices, step_batches):
            n = int(loss_mask.sum())
            if n == 0:
                continue
            inputs, targets, loss_mask = inputs.to(device), targets.to(device), loss_mask.to(device)
            with autocast_context(device, dtype):
                loss = assistant_loss(model, inputs, targets, loss_mask)
            (loss * (n / step_targets)).backward()
            step_loss += float(loss) * n / step_targets
            seen["input_tokens"] += int(sum(train_split.lengths[i] - 1 for i in indices))
            seen["padded_tokens"] += inputs.numel()
            seen["assistant_tokens"] += n
            seen["conversations"] += len(indices)

        if not math.isfinite(step_loss):
            raise SystemExit(f"Non-finite loss at step {step + 1}; weights were not updated")
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        done = step + 1
        if done % args.log_every == 0 or done == total_steps:
            elapsed = time.time() - started
            memory = peak_memory_gib(device)
            log(args.out_dir, "train", step=done, loss=step_loss, lr_factor=factor,
                grad_norm=float(grad_norm), elapsed_seconds=elapsed,
                input_tokens_per_second=seen["input_tokens"] / elapsed, **memory, **seen)
            print(f"step {done}/{total_steps} | loss {step_loss:.4f} | lr x{factor:.3f} | "
                  f"grad {float(grad_norm):.2f} | {seen['input_tokens'] / elapsed:,.0f} tok/s | "
                  f"peak {memory['peak_allocated_gib']:.2f} GiB alloc / "
                  f"{memory['peak_reserved_gib']:.2f} GiB reserved")
        if done % args.eval_every == 0 or done == total_steps:
            dev_loss = evaluate(model, dev_split, dev_batches, device, dtype)
            log(args.out_dir, "dev", step=done, dev_loss=dev_loss)
            print(f"step {done} | dev loss {dev_loss:.4f}")
        if args.save_every and done % args.save_every == 0 and done < total_steps:
            # No RNG state: batches are fixed by the seed above and the model has no dropout.
            save_atomically({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                             "step": done, "seen": seen, "base_dev_loss": base_dev,
                             "elapsed_seconds": time.time() - started, "resumes": resumes,
                             "run": run}, latest)
            print(f"step {done} | saved {latest}")

    checkpoint = {
        "model": model.state_dict(),
        "model_config": asdict(model.cfg),
        "step": total_steps,
        "sft": {**run, "tokens_seen": seen, "final_dev_loss": dev_loss, "base_dev_loss": base_dev},
    }
    path = args.out_dir / "final.pt"
    save_atomically(checkpoint, path)
    summary = {"final_dev_loss": dev_loss, "base_dev_loss": base_dev, "tokens_seen": seen,
               "checkpoint": str(path), "checkpoint_sha256": sha256_file(path),
               "elapsed_seconds": time.time() - started, "resumes": resumes, **peak_memory_gib(device)}
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    latest.unlink(missing_ok=True)  # only needed to resume
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
