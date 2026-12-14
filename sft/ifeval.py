"""IFEval for a MiniPLE checkpoint, with every prompt sent as one user turn.

    python -m sft.ifeval --split dev --checkpoint runs/e0_sft_s1337/final.pt --out runs/e0_sft_s1337/ifeval_dev.json

The task, its prompts and its scoring come unchanged from the pinned
lm-evaluation-harness. --split picks the frozen dev or test half of the 541
prompts from sft/ifeval_split.json (made once by sft.ifeval_split), at the
dataset revision recorded there. Dev is for decisions; test is scored once
for the final report, and an existing test result is never overwritten. Our only addition is the generation side: the prompt
is wrapped in the chat format, decoded greedily (as the task asks), and cut at
<|assistant_end|>. The untuned base model is evaluated the same way, so the
comparison is like for like. The base model never saw the chat tokens, so it is
also scored with --prompt-format raw: <|bos|> and the plain prompt, as in
pretraining. Both base numbers are reported, each under its own name.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sft.generation import ChatGenerator, load_for_generation
from sft.ifeval_split import load_split
from tokenizer_utils import load_fixed_nanochat_tokenizer


PROMPT_FORMATS = {
    "chat": "one user turn in the sft.chat format, greedy decoding",
    "raw": "<|bos|> and the plain prompt text, no chat tokens, greedy decoding",
}


def build_harness_model(checkpoint: Path, tokenizer_dir: Path, max_new_tokens: int,
                        prompt_format: str = "chat", recurrence: int | None = None):
    """An lm-eval model object that only supports generation."""
    if prompt_format not in PROMPT_FORMATS:
        raise ValueError(f"unknown prompt format {prompt_format!r}")
    from lm_eval.api.model import LM

    class MiniPLEChat(LM):
        def __init__(self):
            super().__init__()
            device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
            tokenizer, _ = load_fixed_nanochat_tokenizer(tokenizer_dir)
            self.generator = ChatGenerator(load_for_generation(checkpoint, device, recurrence),
                                           tokenizer, max_new_tokens)
            self.stats = {"answers": 0, "stopped": 0, "answer_tokens": 0}

        def generate_until(self, requests, disable_tqdm: bool = False):
            outputs = []
            for request in tqdm(requests, desc="IFEval answers", disable=disable_tqdm):
                prompt, gen_kwargs = request.args
                if gen_kwargs.get("do_sample"):
                    raise ValueError("This adapter decodes greedily; the task asked for sampling")
                limit = min(int(gen_kwargs.get("max_gen_toks", max_new_tokens)), max_new_tokens)
                if prompt_format == "raw":
                    result = self.generator.complete(prompt, limit)
                else:
                    result = self.generator.answer([{"role": "user", "content": prompt}], limit)
                text = result["text"]
                for stop in gen_kwargs.get("until", []):
                    text = text.split(stop)[0]
                outputs.append(text)
                self.stats["answers"] += 1
                self.stats["stopped"] += result["stopped"]
                self.stats["answer_tokens"] += result["answer_tokens"]
            return outputs

        def loglikelihood(self, requests):
            raise NotImplementedError("Use scripts/evaluate.py for likelihood tasks")

        def loglikelihood_rolling(self, requests):
            raise NotImplementedError("Use scripts/evaluate.py for likelihood tasks")

    return MiniPLEChat()


def run_ifeval(model, revision: str | None = None, limit: int | None = None,
               dataset_kwargs: dict | None = None, indices: list[int] | None = None):
    """Score a model on IFEval; returns (aggregate results, per-prompt samples).

    indices selects prompts by their row in the dataset (the harness's own
    selection mechanism), so the frozen split is scored without touching the task.

    dataset_kwargs replaces the dataset source and exists for the tests, which
    use a few local prompts instead of downloading the full set.
    """
    from lm_eval import simple_evaluate
    from lm_eval.tasks import TaskManager
    from lm_eval.tasks._yaml_loader import load_yaml

    manager = TaskManager()
    config = load_yaml(manager.task_index["ifeval"].yaml_path, resolve_func=True)
    if dataset_kwargs is not None:
        config.update(dataset_kwargs)
    elif revision:
        config["dataset_kwargs"] = {"revision": revision}
    result = simple_evaluate(model=model, tasks=[config], task_manager=manager, num_fewshot=0,
                             limit=limit, samples=None if indices is None else {"ifeval": indices},
                             log_samples=True, random_seed=0,
                             numpy_random_seed=1234, torch_random_seed=1234)
    samples = [
        {"key": s["doc"].get("key"), "prompt": s["doc"]["prompt"], "response": s["resps"][0][0],
         "prompt_level_strict": s["prompt_level_strict_acc"],
         "inst_level_strict": s["inst_level_strict_acc"],
         "prompt_level_loose": s["prompt_level_loose_acc"],
         "inst_level_loose": s["inst_level_loose_acc"]}
        for s in result["samples"]["ifeval"]
    ]
    return result["results"]["ifeval"], samples


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tokenizer-dir", type=Path, default=Path("baselines/validation"))
    parser.add_argument("--recurrence", type=int, help="Passes of a looped checkpoint (default 1)")
    parser.add_argument("--split", choices=("dev", "test"), required=True,
                        help="Frozen half of IFEval to score; test is scored once, at the end")
    parser.add_argument("--split-file", type=Path, default=Path("sft/ifeval_split.json"))
    parser.add_argument("--prompt-format", choices=sorted(PROMPT_FORMATS), default="chat",
                        help="raw is for the untuned base model, next to its chat-format score")
    parser.add_argument("--max-new-tokens", type=int, default=1280,
                        help="The task's own limit is 1280; prompts are short enough to allow it")
    parser.add_argument("--limit", type=int,
                        help="Quick check on the first N prompts of the split; omit for reported scores")
    args = parser.parse_args()
    if args.split == "test" and args.out.exists():
        parser.error(f"{args.out} exists; the test split is scored once and never overwritten")
    if args.split == "test" and args.limit is not None:
        parser.error("--limit is for dev quick checks; the test split is scored whole, once")

    revision, indices, keys = load_split(args.split_file, args.split)
    if args.limit is not None:
        indices, keys = indices[:args.limit], keys[:args.limit]
    model = build_harness_model(args.checkpoint, args.tokenizer_dir, args.max_new_tokens,
                                args.prompt_format, args.recurrence)
    results, samples = run_ifeval(model, revision, indices=indices)
    if sorted(s["key"] for s in samples) != sorted(keys):
        raise SystemExit("Scored prompts differ from the frozen split; the dataset revision may not match")
    report = {
        "checkpoint": str(args.checkpoint),
        "task": "ifeval",
        "dataset_revision": revision,
        "split": args.split,
        "split_file": str(args.split_file),
        "split_keys_sha256": hashlib.sha256(json.dumps(sorted(keys)).encode()).hexdigest(),
        "prompts": len(samples),
        "limit": args.limit,
        "prompt_format": args.prompt_format,
        "prompt_format_description": PROMPT_FORMATS[args.prompt_format],
        "max_new_tokens": args.max_new_tokens,
        "generation": model.stats,
        "results": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, default=str) + "\n")
    samples_path = args.out.with_name(args.out.stem + "_samples.jsonl")
    with samples_path.open("w") as handle:
        for sample in samples:
            handle.write(json.dumps(sample) + "\n")
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
