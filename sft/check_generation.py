"""Check that cached generation gives the same answers as full recomputation.

    python -m sft.check_generation --checkpoint baselines/50b/final_l3_mix.pt \
        --out runs/checks/generation_50b.json --ifeval-dev 20

IFEval and the sample answers use the cached CUDA generator, which stops early
(sft.generation). The plain path recomputes the whole prefix at every token and
is the reference. Both decode greedily, so every answer should match token for
token. Run this on the GPU used for evaluation, for the base model and for each
tuned checkpoint, before trusting any IFEval number.

BF16 kernels differ between the two paths, so a near-tie between the two best
tokens can flip. At the first differing token the report gives the reference
logit gap between the two chosen tokens: a gap close to the BF16 resolution of
the logits (about 0.4% of their size) points to rounding; a large gap points to
a bug. Every prompt and its result are recorded, whatever the outcome.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import sys
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from attention_sinks import FLASH_ATTN_AVAILABLE
from sft.generation import ChatGenerator, load_for_generation
from tokenizer_utils import load_fixed_nanochat_tokenizer


def load_prompts(path: Path | None, ifeval_dev: int, split_file: Path) -> list[dict]:
    prompts = []
    if path is not None:
        for line in path.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                prompts.append({"id": row["id"], "messages": row["messages"]})
    if ifeval_dev:
        from datasets import load_dataset
        from sft.ifeval_split import load_split
        revision, indices, _ = load_split(split_file, "dev")
        rows = load_dataset("google/IFEval", split="train", revision=revision)
        for index in indices[:ifeval_dev]:
            row = rows[index]
            prompts.append({"id": f"ifeval-{row['key']}",
                            "messages": [{"role": "user", "content": row["prompt"]}]})
    return prompts


@torch.inference_mode()
def compare(cached: ChatGenerator, plain: ChatGenerator, prompt: list[int], max_new_tokens: int) -> dict:
    started = time.time()
    fast, fast_info = cached.respond(prompt, max_new_tokens)
    fast_seconds = time.time() - started
    started = time.time()
    slow, slow_info = plain.respond(prompt, max_new_tokens)
    slow_seconds = time.time() - started
    result = {"identical": fast == slow and fast_info["stopped"] == slow_info["stopped"],
              "cached_tokens": len(fast), "plain_tokens": len(slow),
              "cached_stopped": fast_info["stopped"], "plain_stopped": slow_info["stopped"],
              "cached_seconds": round(fast_seconds, 3), "plain_seconds": round(slow_seconds, 3)}
    if fast != slow:
        common = next((i for i, (a, b) in enumerate(zip(fast, slow)) if a != b), min(len(fast), len(slow)))
        result["first_difference"] = common
        if common < min(len(fast), len(slow)):
            device = plain.model.token_embedding.weight.device
            prefix = torch.tensor([prompt + slow[:common]], dtype=torch.long, device=device)
            logits = plain.model(prefix, return_logits=True)["logits"][0, -1].float()
            result["plain_token"], result["cached_token"] = slow[common], fast[common]
            result["reference_logit_gap"] = float(logits[slow[common]] - logits[fast[common]])
            result["reference_top_logit"] = float(logits.max())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, default=Path("sft/prompts/demo.jsonl"))
    parser.add_argument("--ifeval-dev", type=int, default=0,
                        help="Also check the first N prompts of the frozen IFEval dev split")
    parser.add_argument("--split-file", type=Path, default=Path("sft/ifeval_split.json"))
    parser.add_argument("--prompt-format", choices=("chat", "raw"), default="chat",
                        help="raw: plain text after <|bos|>, as sft.ifeval --prompt-format raw")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--recurrence", type=int, help="Passes of a looped checkpoint (default 1)")
    parser.add_argument("--tokenizer-dir", type=Path, default=Path("baselines/validation"))
    args = parser.parse_args()
    if not (torch.cuda.is_available() and FLASH_ATTN_AVAILABLE):
        raise SystemExit("The cached generator needs CUDA and FlashAttention; there is nothing to compare here")

    device = torch.device("cuda:0")
    tokenizer, _ = load_fixed_nanochat_tokenizer(args.tokenizer_dir)
    model = load_for_generation(args.checkpoint, device, args.recurrence)
    cached = ChatGenerator(model, tokenizer, args.max_new_tokens, use_cache=True)
    plain = ChatGenerator(model, tokenizer, args.max_new_tokens, use_cache=False)
    prompts = load_prompts(args.prompts, args.ifeval_dev, args.split_file)
    skipped = []
    if args.prompt_format == "raw":  # a raw prompt is one plain text: no roles, no turns
        skipped = [p["id"] for p in prompts if len(p["messages"]) != 1]
        prompts = [p for p in prompts if len(p["messages"]) == 1]
    if not prompts:
        raise SystemExit("No prompts to check")

    rows = []
    for item in prompts:
        if args.prompt_format == "raw":
            prompt = plain.raw_prompt(item["messages"][0]["content"])
        else:
            prompt = plain.chat_prompt(item["messages"])
        row = {"id": item["id"], **compare(cached, plain, prompt, args.max_new_tokens)}
        rows.append(row)
        print(json.dumps(row))

    report = {
        "checkpoint": str(args.checkpoint),
        "prompt_format": args.prompt_format,
        "max_new_tokens": args.max_new_tokens,
        "prompts": len(rows),
        "skipped_multi_message_prompts": skipped,
        "identical": sum(r["identical"] for r in rows),
        "all_identical": all(r["identical"] for r in rows),
        "environment": {"python": platform.python_version(), "torch": torch.__version__,
                        "cuda": torch.version.cuda, "device": torch.cuda.get_device_name(device)},
        "results": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"{report['identical']}/{len(rows)} answers identical -> {args.out}")


if __name__ == "__main__":
    main()
