"""Where the IFEval dev points are lost, from the per-prompt samples of sft.ifeval.

    python -m sft.ifeval_diagnose --runs e0_base e0_sft_s1337 e3_constraints_s1337 \\
        --out runs/diagnosis/ifeval_dev.json

For each run: instruction-level strict accuracy by IFEval instruction type,
split into the types our constraint data covers and the others; how often an
answer uses a format its prompt did not ask for (all lowercase, all capitals,
wrapped in quotes, a P.S.), which is criterion 3 of Amendment 6; answer
length; and how many correct answers repeat the prompt (the definition of
report/figures.py). The instruction types come from the IFEval dataset at the
revision recorded next to the samples.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sft.add_constraints import UNTAUGHT_VARIED

UNREQUESTED = {
    "lowercase": ("change_case:english_lowercase", lambda r: r == r.lower() and r != r.upper()),
    "capitals": ("change_case:english_capital", lambda r: r == r.upper() and r != r.lower()),
    "quotes": ("startend:quotation", lambda r: len(r.strip()) > 2 and r.strip()[0] == r.strip()[-1] == '"'),
    "postscript": ("detectable_content:postscript", lambda r: bool(re.search(r"^\s*p\.\s?s\.", r, re.I | re.M))),
}


def ngrams(text: str, n: int = 8) -> set:
    words = re.findall(r"\w+", text.lower())
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


def repeats_prompt(sample: dict) -> bool:
    prompt = ngrams(sample["prompt"])
    return bool(prompt) and len(prompt & ngrams(sample["response"])) >= len(prompt) / 2


def diagnose(samples: list[dict], instructions: dict) -> dict:
    by_type = defaultdict(lambda: [0, 0])
    unrequested = {name: 0 for name in UNREQUESTED}
    for s in samples:
        ids = instructions[s["key"]]
        for type_id, followed in zip(ids, s["inst_level_strict"]):
            by_type[type_id][0] += int(followed)
            by_type[type_id][1] += 1
        for name, (type_id, test) in UNREQUESTED.items():
            if type_id not in ids and test(s["response"]):
                unrequested[name] += 1
    covered = [v for t, v in by_type.items() if t not in UNTAUGHT_VARIED]
    other = [v for t, v in by_type.items() if t in UNTAUGHT_VARIED]
    correct = [s for s in samples if s["prompt_level_strict"]]
    return {
        "prompts": len(samples),
        "prompt_level_strict": len(correct),
        "correct_repeating_prompt": sum(map(repeats_prompt, correct)),
        "instructions_followed": {"covered": [sum(v[0] for v in covered), sum(v[1] for v in covered)],
                                  "not_covered": [sum(v[0] for v in other), sum(v[1] for v in other)]},
        "unrequested_formats": {**unrequested, "total": sum(unrequested.values())},
        "mean_response_words": sum(len(s["response"].split()) for s in samples) / max(1, len(samples)),
        "by_type": {t: {"followed": v[0], "total": v[1]} for t, v in sorted(by_type.items())},
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="+", required=True, help="Run names under runs/")
    parser.add_argument("--split", default="dev")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    from datasets import load_dataset

    reports, instructions, revision = {}, None, None
    for run in args.runs:
        summary = json.loads(Path(f"runs/{run}/ifeval_{args.split}.json").read_text())
        if instructions is None or summary["dataset_revision"] != revision:
            revision = summary["dataset_revision"]
            data = load_dataset("google/IFEval", split="train", revision=revision)
            instructions = {row["key"]: row["instruction_id_list"] for row in data}
        lines = Path(f"runs/{run}/ifeval_{args.split}_samples.jsonl").read_text().splitlines()
        reports[run] = diagnose([json.loads(line) for line in lines], instructions)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(reports, indent=2) + "\n")
    for run, r in reports.items():
        print(f"{run}: prompts {r['prompt_level_strict']}/{r['prompts']} "
              f"(repeating the prompt {r['correct_repeating_prompt']}), instructions covered "
              f"{r['instructions_followed']['covered']}, not covered {r['instructions_followed']['not_covered']}, "
              f"unrequested formats {r['unrequested_formats']['total']}")


if __name__ == "__main__":
    main()
