"""Answer a fixed prompt set with a checkpoint and save the answers.

    python -m sft.sample --checkpoint runs/e0_sft_s1337/final.pt \
        --prompts sft/prompts/demo.jsonl --out runs/e0_sft_s1337/demo_answers.jsonl

Decoding is greedy, so the same checkpoint always gives the same answers.
These samples illustrate behaviour for the report and the discussion; scores
come from IFEval and the benchmarks, not from these answers.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sft.generation import ChatGenerator, load_for_generation
from tokenizer_utils import load_fixed_nanochat_tokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, default=Path("sft/prompts/demo.jsonl"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tokenizer-dir", type=Path, default=Path("baselines/validation"))
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--recurrence", type=int, help="Passes of a looped checkpoint (default 1)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer, _ = load_fixed_nanochat_tokenizer(args.tokenizer_dir)
    generator = ChatGenerator(load_for_generation(args.checkpoint, device, args.recurrence), tokenizer,
                              args.max_new_tokens)
    prompts = [json.loads(line) for line in args.prompts.read_text().splitlines() if line.strip()]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as handle:
        for prompt in prompts:
            result = generator.answer(prompt["messages"])
            row = {"id": prompt["id"], "messages": prompt["messages"], **result}
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"--- {prompt['id']} ({result['answer_tokens']} tokens, "
                  f"{'stopped' if result['stopped'] else 'hit the limit'})\n{result['text']}\n")


if __name__ == "__main__":
    main()
