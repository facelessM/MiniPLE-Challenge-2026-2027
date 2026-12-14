"""Where the IFEval dev points are lost, from the per-prompt samples of sft.ifeval.

    python -m sft.ifeval_diagnose --runs e0_base e0_sft_s1337 e3_constraints_s1337 \\
        --out runs/diagnosis/ifeval_dev.json

For each run: instruction-level strict accuracy by IFEval instruction type,
split into the types our constraint data covers and the others, and how often
the answer at least tried (opened a quotation mark, wrote a bullet or an
asterisk, the end phrase or the P.S. marker somewhere, almost no capitals...);
how often an answer uses a format its prompt did not ask for (all lowercase, all
capitals, wrapped in quotes, a P.S.), which is criterion 3 of Amendment 6; how
many answers run to the token limit, and how the prompts with such answers
score; and how many correct answers repeat the prompt (the definition of
report/figures.py). The instruction types come from the IFEval dataset at the
revision recorded next to the samples, or from a local copy of its
input_data.jsonl (--ifeval-jsonl).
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


def _letters(text: str) -> list[str]:
    return [c for c in text if c.isalpha()]


def attempted(type_id: str, kwargs: dict, response: str) -> bool | None:
    """Whether the answer at least tried to follow a covered instruction; None if not measured."""
    low = response.lower()
    if type_id == "startend:end_checker":
        return kwargs["end_phrase"].lower() in low
    if type_id == "detectable_content:postscript":
        return kwargs["postscript_marker"].lower() in low
    if type_id == "detectable_format:number_bullet_lists":
        return bool(re.search(r"^\s*[*-]\s", response, re.M))
    if type_id == "detectable_format:number_highlighted_sections":
        return "*" in response
    if type_id == "punctuation:no_comma":
        return response.count(",") <= 2
    if type_id == "change_case:english_lowercase":
        return bool(_letters(response)) and sum(c.isupper() for c in response) <= 3
    if type_id == "change_case:english_capital":
        return bool(_letters(response)) and sum(c.islower() for c in response) <= 10
    if type_id == "startend:quotation":
        return response.strip().startswith('"')
    if type_id == "keywords:existence":
        return any(w.lower() in low for w in kwargs["keywords"])
    if type_id == "keywords:forbidden_words":
        return sum(w.lower() in low for w in kwargs["forbidden_words"]) <= 1
    if type_id == "length_constraints:number_paragraphs":
        return bool(re.search(r"\*\s?\*\s?\*", response))
    return None


def ngrams(text: str, n: int = 8) -> set:
    words = re.findall(r"\w+", text.lower())
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


def repeats_prompt(sample: dict) -> bool:
    prompt = ngrams(sample["prompt"])
    return bool(prompt) and len(prompt & ngrams(sample["response"])) >= len(prompt) / 2


class _Any(dict):
    def __getitem__(self, key):
        return ["x"] if key in ("keywords", "forbidden_words") else "x"


_ANY = _Any()


def diagnose(samples: list[dict], instructions: dict, kwargs: dict | None = None,
             cut: dict | None = None) -> dict:
    """instructions and kwargs by prompt key; cut[key] is True if the answer ran to the token limit."""
    by_type = defaultdict(lambda: [0, 0, 0])  # followed, total, attempted
    unrequested = {name: 0 for name in UNREQUESTED}
    for s in samples:
        ids = instructions[s["key"]]
        for i, (type_id, followed) in enumerate(zip(ids, s["inst_level_strict"])):
            by_type[type_id][0] += int(followed)
            by_type[type_id][1] += 1
            if kwargs is not None and attempted(type_id, kwargs[s["key"]][i], s["response"]):
                by_type[type_id][2] += 1
        for name, (type_id, test) in UNREQUESTED.items():
            if type_id not in ids and test(s["response"]):
                unrequested[name] += 1
    covered = [v for t, v in by_type.items() if t not in UNTAUGHT_VARIED]
    other = [v for t, v in by_type.items() if t in UNTAUGHT_VARIED]
    correct = [s for s in samples if s["prompt_level_strict"]]
    loops = None
    if cut is not None:
        ran_on = [s for s in samples if cut[s["key"]]]
        loops = {"answers_at_limit": len(ran_on),
                 "correct_at_limit": sum(s["prompt_level_strict"] for s in ran_on),
                 "correct_ended": len(correct) - sum(s["prompt_level_strict"] for s in ran_on)}
    return {
        "prompts": len(samples),
        "prompt_level_strict": len(correct),
        "correct_repeating_prompt": sum(map(repeats_prompt, correct)),
        "instructions_followed": {"covered": [sum(v[0] for v in covered), sum(v[1] for v in covered)],
                                  "not_covered": [sum(v[0] for v in other), sum(v[1] for v in other)]},
        "unrequested_formats": {**unrequested, "total": sum(unrequested.values())},
        "mean_response_words": sum(len(s["response"].split()) for s in samples) / max(1, len(samples)),
        "token_limit": loops,
        "by_type": {t: {"followed": v[0], "total": v[1],
                        **({"attempted": v[2]} if kwargs is not None and attempted(t, _ANY, "") is not None else {})}
                    for t, v in sorted(by_type.items())},
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="+", required=True, help="Run names under runs/")
    parser.add_argument("--split", default="dev")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ifeval-jsonl", type=Path, help="Local input_data.jsonl instead of the dataset")
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--tokenizer-dir", type=Path, default=Path("baselines/validation"))
    args = parser.parse_args(argv)

    from tokenizer_utils import load_fixed_nanochat_tokenizer
    tokenizer, _ = load_fixed_nanochat_tokenizer(args.tokenizer_dir)

    reports, rows, revision = {}, None, None
    for run in args.runs:
        summary = json.loads((args.runs_dir / run / f"ifeval_{args.split}.json").read_text())
        if args.ifeval_jsonl is not None and rows is None:
            rows = [json.loads(line) for line in args.ifeval_jsonl.read_text().splitlines()]
        elif args.ifeval_jsonl is None and (rows is None or summary["dataset_revision"] != revision):
            from datasets import load_dataset
            revision = summary["dataset_revision"]
            rows = list(load_dataset("google/IFEval", split="train", revision=revision))
        instructions = {row["key"]: row["instruction_id_list"] for row in rows}
        kwargs = {row["key"]: row["kwargs"] for row in rows}
        lines = (args.runs_dir / run / f"ifeval_{args.split}_samples.jsonl").read_text().splitlines()
        samples = [json.loads(line) for line in lines]
        limit = summary.get("max_new_tokens", 1280)
        cut = {s["key"]: len(tokenizer.encode(s["response"], add_special_tokens=False).ids) >= limit - 10
               for s in samples}
        reports[run] = diagnose(samples, instructions, kwargs, cut)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(reports, indent=2) + "\n")
    for run, r in reports.items():
        print(f"{run}: prompts {r['prompt_level_strict']}/{r['prompts']} "
              f"(repeating the prompt {r['correct_repeating_prompt']}), instructions covered "
              f"{r['instructions_followed']['covered']}, not covered {r['instructions_followed']['not_covered']}, "
              f"unrequested formats {r['unrequested_formats']['total']}, at the token limit {r['token_limit']}")


if __name__ == "__main__":
    main()
