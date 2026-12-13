"""Does the model follow a constraint it was taught when the wording changes?

    python experiments/constraint_wording_check.py --checkpoint runs/e2_constraints_s1337/final.pt

Takes 20 questions from the SFT dev split (never trained on) and asks each one with
our training wording, with an IFEval-style wording and with no constraint. Only
the start of the answer (25 tokens) is generated and checked, with greedy decoding.
Exploratory: it explains the IFEval score of experiment 2 and decides nothing.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sft.add_constraints import TEMPLATES, decode_conversation
from sft.chat import ChatTokens
from sft.data import ConversationSplit
from sft.generation import ChatGenerator, load_for_generation
from tokenizer_utils import load_fixed_nanochat_tokenizer

IFEVAL_STYLE = {
    "lowercase": "Your entire response should be in English, and in all lowercase letters. "
                 "No capital letters are allowed.",
    "uppercase": "Your entire response should be in English, and in all capital letters.",
    "quotes": "Wrap your entire response with double quotation marks.",
}


def follows(kind: str, text: str) -> bool:
    letters = [c for c in text if c.isalpha()]
    return {"lowercase": all(c.islower() for c in letters),
            "uppercase": all(c.isupper() for c in letters),
            "quotes": text.lstrip()[:1] == '"'}[kind]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data/sft/e2_constraints"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    tokenizer, _ = load_fixed_nanochat_tokenizer(Path("baselines/validation"))
    tokens = ChatTokens.from_tokenizer(tokenizer)
    dev = ConversationSplit(args.data_dir, "dev")
    questions = []
    for i in range(len(dev)):
        turns = decode_conversation(dev[i][0].tolist(), tokenizer, tokens)
        question, answer = turns[0]["content"], turns[1]["content"]
        if len(question.split()) < 40 and len(answer.split()) > 40:
            questions.append(question.rstrip())
        if len(questions) == 20:
            break

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    generator = ChatGenerator(load_for_generation(args.checkpoint, device), tokenizer, use_cache=False)
    rng = random.Random(1)
    result = {"checkpoint": str(args.checkpoint), "questions": len(questions), "device": str(device),
              "followed": {}}
    for kind, ifeval_text in IFEVAL_STYLE.items():
        counts = {"our_wording": 0, "ifeval_wording": 0, "no_constraint": 0}
        for question in questions:
            for name, text in (("our_wording", rng.choice(TEMPLATES[kind])),
                               ("ifeval_wording", ifeval_text), ("no_constraint", "")):
                prompt = f"{question}\n\n{text}".strip()
                answer = generator.answer([{"role": "user", "content": prompt}], 25)["text"]
                counts[name] += follows(kind, answer)
        result["followed"][kind] = counts
    print(json.dumps(result, indent=2))
    if args.out:
        args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
