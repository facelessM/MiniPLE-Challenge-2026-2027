"""Add checkable constraints, in our own words, to a prepared SFT dataset.

    python -m sft.add_constraints --source data/sft/e0_smoltalk --out-dir data/sft/e2_constraints

Plain SFT taught the model to chat but not to respect constraints. SmolTalk's
constraint subset cannot be used: it repeats the sentences with which IFEval,
our benchmark, states its constraints, and docs/TRACKS.md keeps evaluation
templates out of the tuning data. So this script builds the examples from the
conversations we already train on:

* some constraints describe what an answer already does ("stay under 120 words"
  next to a 110-word answer), so the answer does not change;
* others need a small mechanical edit of the answer (all small letters, capitals,
  a fixed closing line, quotation marks).

Every constraint is checked on the final answer, and an example that fails is
left as it was. No constraint sentence may share 5 consecutive words with an
IFEval prompt. Only the train split changes: dev and test are copied, so their
losses stay comparable with the source dataset. Conversation order is kept.

Several IFEval constraint types are deliberately not taught (UNTAUGHT), to see
whether the model learns to follow constraints or only the ones it has seen.

--wording basic is experiment 2: the fixed sentences in TEMPLATES. --wording varied
is experiment 3: the patterns of sft/constraint_wordings.py, four more kinds of
constraint, and constraints written on the same line as the question as well as apart.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import re
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sft.chat import ChatTokens, InvalidConversation, render_conversation
from sft import constraint_wordings as varied
from sft.data import ConversationSplit, write_split
from sft.prepare import sha256_file, split_summary, word_ngrams
from tokenizer_utils import load_fixed_nanochat_tokenizer

TEMPLATE_NGRAM = 5
# IFEval types with no counterpart below; the others are the taught ones.
UNTAUGHT = (
    "change_case:capital_word_frequency", "combination:repeat_prompt", "combination:two_responses",
    "detectable_content:number_placeholders", "detectable_content:postscript",
    "detectable_format:constrained_response", "detectable_format:json_format",
    "detectable_format:multiple_sections", "detectable_format:number_highlighted_sections",
    "detectable_format:title", "keywords:letter_frequency", "language:response_language",
    "length_constraints:nth_paragraph_first_word", "punctuation:no_comma",
)

UNTAUGHT_VARIED = tuple(t for t in UNTAUGHT if t not in (
    "punctuation:no_comma", "detectable_content:postscript", "detectable_format:number_highlighted_sections"))

TEMPLATES = {
    "max_words": ["Stay under {n} words.", "Cap the reply below {n} words, please.",
                  "I have little space, so use fewer words than {n}.", "Keep this short: under {n} words."],
    "min_words": ["Give me {n} words or more.", "Make it long, {n} words at the very least.",
                  "Go into detail and pass the {n}-word mark.", "I need a full answer, not shorter than {n} words."],
    "max_sentences": ["Keep it to {n} sentences or fewer.", "Use {n} sentences at most.",
                      "Do not go past {n} sentences."],
    "paragraphs": ["Split the reply into {n} paragraphs with an empty line between them.",
                   "Use {n} paragraphs, no more and no less.", "I want {n} paragraphs."],
    "bullets": ["Lay it out as a bulleted list with {n} items.", "I want {n} bullets in the reply, not more.",
                "Give {n} bulleted items."],
    "include": ["Work these words into your reply: {w}.", "Somewhere in the reply, use: {w}.",
                "The reply has to mention the following: {w}."],
    "avoid": ["Answer without ever writing: {w}.", "Leave this out of the reply: {w}.",
              "Never use the following in your reply: {w}."],
    "repeat_word": ["Use \"{w}\" no fewer than {n} times.", "Bring up \"{w}\" {n} times or more."],
    "lowercase": ["Type everything in small letters, even names.", "Small letters only, with no capitals anywhere.",
                  "Skip capitals completely, also at the start of a sentence."],
    "uppercase": ["Write the whole reply in capitals.", "Use capitals from start to finish.",
                  "Capitals only, please."],
    "closing": ["Close with this exact line: {s}", "Make this the last line of the reply: {s}",
                "The final sentence has to be: {s}"],
    "quotes": ["Put the full reply between double quotes.", "Open and close the reply with a double quote."],
}
EDITS = ("lowercase", "uppercase", "closing", "quotes")
CLOSINGS = ["Good luck with it.", "That is all for now.", "I hope this is useful.", "Take it one step at a time.",
            "Write back once you have tried it.", "Thanks for reading.", "And that is the whole story.",
            "Now it is your turn.", "Have a great day.", "Feel free to try it yourself.",
            "This is only a starting point.", "Enjoy the process."]
STOPWORDS = set("about after again against because before being below between could during every first "
                "found given having itself might other others shall should since still their there these "
                "those three through under until using where which while whose within without would "
                "answer reply write please provide response question words".split())

WORD = re.compile(r"[A-Za-z][A-Za-z'-]*")
HIGHLIGHT = re.compile(r"\*[^\n*]+\*")
BULLET = re.compile(r"^[-*] +\S", re.M)
MARKUP = re.compile(r"^\s*([-*#>|]|\d+[.)])\s|```", re.M)


def n_words(text: str) -> int:
    return len(text.split())


def n_sentences(text: str) -> int:
    return len(re.findall(r"[.!?]+[\"')*]*(?=\s|$)", text))


def paragraphs(text: str) -> list[str]:
    return [p for p in re.split(r"\n\s*\n", text) if p.strip()]


def occurrences(word: str, text: str) -> int:
    return len(re.findall(rf"(?<![\w'-]){re.escape(word)}(?![\w'-])", text, re.I))


def content_words(text: str) -> list[str]:
    """Distinct lower-case words of 5 to 12 letters, in order, without common ones."""
    words = [w for w in WORD.findall(text) if w.isalpha() and w.islower()]
    return list(dict.fromkeys(w for w in words if 5 <= len(w) <= 12 and w not in STOPWORDS))


def edit_answer(kind: str, answer: str, rng: random.Random, upper_words: int = 80) -> tuple[str, dict] | None:
    """The answer changed so that it satisfies an EDITS constraint, or None if unsuitable."""
    if "```" in answer:
        return None
    if kind == "lowercase":
        return answer.lower(), {}
    if kind == "uppercase":  # capitals cost many more tokens, so short answers only
        return (answer.upper(), {}) if n_words(answer) <= upper_words else None
    if kind == "closing":
        closing = rng.choice(CLOSINGS)
        return f"{answer.rstrip()}\n\n{closing}", {"s": closing}
    if kind == "quotes":
        return (f'"{answer.strip()}"', {}) if '"' not in answer else None
    if kind == "no_commas":  # removing many commas would make the text hard to read
        return (answer.replace(",", ""), {}) if answer.count(",") <= 20 else None
    if kind == "postscript":
        return f"{answer.rstrip()}\n\nP.S. {rng.choice(CLOSINGS)}", {}
    if kind == "highlight":
        pool = content_words(answer)
        if "*" in answer or len(pool) < 3:
            return None
        chosen = rng.sample(pool, rng.randint(2, 3))
        for word in chosen:
            answer = re.sub(rf"(?<![\w'*-]){word}(?![\w'*-])", f"*{word}*", answer, count=1)
        return answer, {"n": len(chosen)}
    raise ValueError(kind)


def describe_answer(kind: str, question: str, answer: str, rng: random.Random) -> dict | None:
    """Values for a constraint that the answer already satisfies, or None if it has none."""
    words, plain = n_words(answer), not MARKUP.search(answer)
    if kind == "max_words" and words >= 10:
        step = 10 if words < 200 else 50
        return {"n": (int(words * rng.uniform(1.0, 1.2)) // step + 1) * step}
    if kind == "min_words" and words >= 40:
        step = 10 if words < 200 else 50
        n = int(words * rng.uniform(0.8, 1.0)) // step * step
        return {"n": n} if n else None
    if kind == "max_sentences" and plain and 1 <= n_sentences(answer) <= 12:
        return {"n": max(2, n_sentences(answer) + rng.randint(0, 1))}
    if kind == "min_sentences" and plain and n_sentences(answer) >= 3:
        return {"n": max(2, n_sentences(answer) - rng.randint(0, 2))}
    if kind == "paragraphs" and plain and 2 <= len(paragraphs(answer)) <= 7:
        return {"n": len(paragraphs(answer))}
    if kind == "bullets" and 2 <= len(BULLET.findall(answer)) <= 12:
        return {"n": len(BULLET.findall(answer))}
    if kind == "include":
        pool = [w for w in content_words(answer) if not occurrences(w, question)]
        if len(pool) >= 3:
            return {"w": ", ".join(rng.sample(pool, rng.randint(1, 3)))}
    if kind == "avoid":
        pool = [w for w in content_words(question) if not occurrences(w, answer)]
        if pool:
            return {"w": ", ".join(rng.sample(pool, min(len(pool), rng.randint(1, 2))))}
    if kind == "repeat_word":
        pool = [w for w in content_words(answer) if 2 <= occurrences(w, answer) <= 6]
        if pool:
            word = rng.choice(pool)
            return {"w": word, "n": occurrences(word, answer)}
    return None


def satisfied(kind: str, values: dict, answer: str) -> bool:
    """Independent check of one constraint on the final answer."""
    if kind == "max_words":
        return n_words(answer) < values["n"]
    if kind == "min_words":
        return n_words(answer) >= values["n"]
    if kind == "max_sentences":
        return n_sentences(answer) <= values["n"]
    if kind == "min_sentences":
        return n_sentences(answer) >= values["n"]
    if kind == "no_commas":
        return "," not in answer
    if kind == "postscript":
        return paragraphs(answer)[-1].startswith("P.S.")
    if kind == "highlight":
        return len(HIGHLIGHT.findall(answer)) >= values["n"]
    if kind == "paragraphs":
        return len(paragraphs(answer)) == values["n"]
    if kind == "bullets":
        return len(BULLET.findall(answer)) == values["n"]
    if kind == "include":
        return all(occurrences(w, answer) for w in values["w"].split(", "))
    if kind == "avoid":
        return not any(occurrences(w, answer) for w in values["w"].split(", "))
    if kind == "repeat_word":
        return occurrences(values["w"], answer) >= values["n"]
    if kind == "lowercase":
        return answer == answer.lower()
    if kind == "uppercase":
        return answer == answer.upper()
    if kind == "closing":
        return answer.endswith(values["s"])
    if kind == "quotes":
        return len(answer) > 2 and answer[0] == answer[-1] == '"'
    raise ValueError(kind)


def constrain_turn(question: str, answer: str, rng: random.Random, forbidden: set,
                   counts: Counter) -> tuple[str, str, list[str]] | None:
    """Question with one or two constraints and an answer that satisfies them."""
    edit = None
    if rng.random() < 0.4:
        kind = rng.choice(EDITS)
        edited = edit_answer(kind, answer, rng)
        if edited is not None:
            edit, answer = (kind, edited[1]), edited[0]
    chosen = [edit] if edit else []
    if edit is None or rng.random() < 0.5:
        kinds = [k for k in TEMPLATES if k not in EDITS]
        rng.shuffle(kinds)
        for kind in kinds:
            values = describe_answer(kind, question, answer, rng)
            if values is not None:
                chosen.append((kind, values))
                break
    if not chosen:
        return None
    if not all(satisfied(kind, values, answer) for kind, values in chosen):
        counts["rejected: check failed"] += 1
        return None
    rng.shuffle(chosen)
    # A closing line must not be followed by another sentence, which would look like part of it.
    chosen.sort(key=lambda c: c[0] == "closing")
    text = " ".join(rng.choice(TEMPLATES[kind]).format(**values) for kind, values in chosen)
    if word_ngrams(text, TEMPLATE_NGRAM) & forbidden:
        counts["rejected: wording close to IFEval"] += 1
        return None
    first = rng.random() < 0.2 and chosen[-1][0] != "closing"
    question = f"{text}\n\n{question}" if first else f"{question.rstrip()}\n\n{text}"
    return question, answer, [kind for kind, _ in chosen]


def constrain_turn_varied(question: str, answer: str, rng: random.Random, forbidden: set,
                          counts: Counter) -> tuple[str, str, list[str]] | None:
    """Like constrain_turn, with the varied wordings, more edits and freer placement."""
    edit = None
    if rng.random() < 0.6:
        kind = rng.choice(varied.EDITS)
        edited = edit_answer(kind, answer, rng, upper_words=250)
        if edited is not None:
            edit, answer = (kind, edited[1]), edited[0]
    chosen = [edit] if edit else []
    if edit is None or rng.random() < 0.5:
        kinds = [k for k in varied.PATTERNS if k not in varied.EDITS]
        if edit and edit[0] in ("closing", "postscript"):
            kinds.remove("paragraphs")  # the added line would count as a paragraph
        rng.shuffle(kinds)
        for kind in kinds:
            values = describe_answer(kind, question, answer, rng)
            if values is not None:
                chosen.append((kind, values))
                break
    if not chosen:
        return None
    if not all(satisfied(kind, values, answer) for kind, values in chosen):
        counts["rejected: check failed"] += 1
        return None
    rng.shuffle(chosen)
    # A closing line must not be followed by another sentence, which would look like part of it.
    chosen.sort(key=lambda c: c[0] == "closing")
    for _ in range(10):
        text = " ".join(varied.sentence(kind, values, rng) for kind, values in chosen)
        if not word_ngrams(text, TEMPLATE_NGRAM) & forbidden:
            break
        counts["redrawn: wording close to IFEval"] += 1
    else:
        counts["rejected: wording close to IFEval"] += 1
        return None
    gap = rng.choice([" ", " ", "\n", "\n\n"]) if question.rstrip()[-1:] in ".?!" else "\n\n"
    first = rng.random() < 0.2 and chosen[-1][0] != "closing"
    question = f"{text}{gap}{question}" if first else f"{question.rstrip()}{gap}{text}"
    return question, answer, [kind for kind, _ in chosen]


def decode_conversation(ids, tokenizer, tokens: ChatTokens) -> list[dict]:
    """Turns of one tokenized conversation; the inverse of sft.chat.render_conversation."""
    turns, start = [], None
    roles = {tokens.user_start: ("user", tokens.user_end),
             tokens.assistant_start: ("assistant", tokens.assistant_end)}
    for position, token in enumerate(ids):
        if token in roles:
            start = position + 1
            role, end = roles[token]
        elif start is not None and token == end:
            turns.append({"role": role,
                          "content": tokenizer.decode(ids[start:position], skip_special_tokens=False)})
            start = None
    return turns


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, required=True, help="Dataset written by sft.prepare")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--fraction", type=float, default=0.5, help="Share of user turns to constrain")
    parser.add_argument("--wording", choices=["basic", "varied"], default="basic")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--tokenizer-dir", type=Path, default=Path("baselines/validation"))
    args = parser.parse_args(argv)
    if not 0 < args.fraction <= 1:
        parser.error("--fraction must be in (0, 1]")
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        parser.error(f"{args.out_dir} is not empty")

    from datasets import load_dataset

    source = json.loads((args.source / "manifest.json").read_text())
    for name, digest in source["files"].items():
        if sha256_file(args.source / name) != digest:
            raise SystemExit(f"{args.source / name} does not match its manifest")
    leak = source["recipe"]["leak_check"]
    prompts = load_dataset(leak["dataset"], split="train", revision=source["leak_check_revision"])["prompt"]
    forbidden = set().union(*(word_ngrams(p, TEMPLATE_NGRAM) for p in prompts))
    leak_ngrams = set().union(*(word_ngrams(p, leak["ngram_words"]) for p in prompts))

    tokenizer, _ = load_fixed_nanochat_tokenizer(args.tokenizer_dir)
    tokens = ChatTokens.from_tokenizer(tokenizer)
    train = ConversationSplit(args.source, "train")
    index = [json.loads(line) for line in (args.source / "index.jsonl").read_text().splitlines()]
    train_index = [row for row in index if row["split"] == "train"]
    if len(train_index) != len(train):
        raise SystemExit("index.jsonl and the train split do not agree")

    constrain = {"basic": constrain_turn, "varied": constrain_turn_varied}[args.wording]
    rows, counts, kinds_seen = [], Counter(), Counter()
    for i, entry in enumerate(train_index):
        ids, mask = (part.tolist() for part in train[i])
        turns = decode_conversation(ids, tokenizer, tokens)
        counts["conversations"] += 1
        rng = random.Random(f"{args.seed}:{entry['key']}")
        used = []
        if render_conversation(turns, tokenizer, tokens) != (ids, mask):
            counts["kept as is: text does not round-trip"] += 1
        else:
            for t in range(0, len(turns), 2):
                counts["user turns"] += 1
                if rng.random() >= args.fraction:
                    continue
                result = constrain(turns[t]["content"], turns[t + 1]["content"], rng, forbidden, counts)
                if result is None:
                    continue
                turns[t]["content"], turns[t + 1]["content"], kinds = result
                used.append(kinds)
        if used:
            user_text = " ".join(t["content"] for t in turns if t["role"] == "user")
            try:
                new = render_conversation(turns, tokenizer, tokens)
            except InvalidConversation:
                new = None
            if new is None or len(new[0]) > source["recipe"]["max_tokens"]:
                counts["kept as is: too long or invalid"] += 1
                used = []
            elif word_ngrams(user_text, leak["ngram_words"]) & leak_ngrams:
                counts["kept as is: overlaps IFEval"] += 1
                used = []
            else:
                ids, mask = new
        counts["constrained conversations"] += bool(used)
        counts["constrained turns"] += len(used)
        kinds_seen.update(kind for kinds in used for kind in kinds)
        rows.append((ids, mask))
        entry.update(tokens=len(ids), assistant_tokens=sum(mask), constraints=used)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_split(args.out_dir, "train", rows)
    for path in sorted(args.source.glob("*_*")):
        if path.name.startswith(("dev_", "test_")):
            shutil.copyfile(path, args.out_dir / path.name)
    with (args.out_dir / "index.jsonl").open("w", newline="\n") as handle:
        for row in index:
            handle.write(json.dumps(row) + "\n")
    files = sorted(p for p in args.out_dir.iterdir() if p.name != "manifest.json")
    manifest = {
        **{k: source[k] for k in ("recipe", "dataset_revision", "leak_check_revision", "tokenizer_sha256",
                                  "dev", "test")},
        "train": split_summary(rows),
        "constraints": {"source_manifest_sha256": sha256_file(args.source / "manifest.json"),
                        "wording": args.wording, "fraction": args.fraction, "seed": args.seed, "template_ngram": TEMPLATE_NGRAM,
                        "counts": dict(sorted(counts.items())), "kinds": dict(sorted(kinds_seen.items())),
                        "untaught_ifeval_types": UNTAUGHT if args.wording == "basic" else UNTAUGHT_VARIED},
        "files": {p.name: sha256_file(p) for p in files},
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: manifest[k] for k in ("train", "constraints")}, indent=2))


if __name__ == "__main__":
    main()
