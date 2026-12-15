"""Preference pairs that differ only in what a constraint asks for (Part C).

    python -m sft.make_pairs --source data/sft/e0_smoltalk --out-dir data/pairs/e6_pairs

Each pair is one user turn and two answers. The answers are the original
SmolTalk answer and a copy changed in one way:

* edit pairs: the copy is edited (small letters, capitals, no commas, a closing
  line, quotation marks, a P.S., highlighted words) and the request asks for
  that edit, so the edited answer is preferred;
* near misses: for quotation marks, small letters and capitals, half of the
  edit pairs set the edited answer against one that is edited only in part
  (opening quotation mark only, a few capitals left, the last paragraph not in
  capitals). On IFEval dev this is how experiment 3 fails these kinds: it
  opens the quotation mark in 25 of 26 answers and closes it in 6;
* symmetric pairs: the same edits, with no constraint in the request, so the
  original is preferred and "always edit" is not a solution;
* deletion pairs: the copy lacks a sentence, a bullet or a paragraph break, and
  the constraint (include or avoid a word, a word count, a sentence count...)
  decides which of the two answers is preferred;
* double pairs: two constraints, and the other answer breaks exactly one.

Only the first user turn of a conversation is used, and every conversation gives
at most one pair. A constraint is accepted only when the preferred answer meets
it and the other answer clearly breaks it, under our counters and under a
second, IFEval-like way of counting (words as \\w+ runs, keywords as substrings,
bullets as lines starting with "*" or "-"). Count constraints need a margin on
both sides, so a pair cannot flip between two ways of counting.

The kinds are drawn so that each has the same number of pairs. Where a pair can go
either way (symmetric or not, which count a bullet or paragraph constraint names,
which constraint a double pair breaks), the choice keeps the preferred answer the
longer one in half of the pairs: DPO is known to learn "longer is better" otherwise.

Constraint sentences come from sft/constraint_wordings.py, the wordings of
experiment 3, with the same IFEval filters: no sentence shares 5 words with an
IFEval prompt and no user turn shares 8.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import random
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sft import constraint_wordings as wordings
from sft.add_constraints import (BULLET, CLOSINGS, HIGHLIGHT, MARKUP, TEMPLATE_NGRAM, content_words,
                                 decode_conversation, edit_answer, n_sentences, n_words, occurrences,
                                 paragraphs, satisfied)
from sft.chat import ChatTokens, InvalidConversation, render_conversation
from sft.data import ConversationSplit
from sft.prepare import sha256_file, word_ngrams

EDIT_KINDS = wordings.EDITS
DELETION_KINDS = ("include", "avoid", "repeat_word", "min_words", "max_words", "min_sentences",
                  "max_sentences", "bullets", "paragraphs")
KINDS = EDIT_KINDS + DELETION_KINDS
# Edits that do the same thing to any text, so a double pair can apply them to both answers.
COMBINABLE_EDITS = ("lowercase", "uppercase", "no_commas", "closing", "quotes", "postscript")
DOUBLE_KINDS = tuple(k for k in DELETION_KINDS if k != "bullets")  # an edit can hide a bullet marker
SHORTER_PREFERRED = ("avoid", "max_words", "max_sentences", "paragraphs")
NEAR_MISS_KINDS = ("quotes", "lowercase", "uppercase")
SENTENCE_END = re.compile(r"[.!?]+[\"')*]*(?=\s|$)")
IFEVAL_BULLET = re.compile(r"^\s*\*[^\*].*$|^\s*-.*$", re.M)
MAX_ANSWER_TOKENS = 1024


# ---------------------------------------------------------------- checking

def words_both(text: str) -> tuple[int, int]:
    return n_words(text), len(re.findall(r"\w+", text))


def bullets_both(text: str) -> tuple[int, int]:
    return len(BULLET.findall(text)), len(IFEVAL_BULLET.findall(text))


def keyword_counts(word: str, text: str) -> tuple[int, int]:
    return occurrences(word, text), text.lower().count(word.lower())


def verdict(kind: str, values: dict, text: str) -> bool | None:
    """True if the text clearly meets the constraint, False if it clearly breaks it, None if unsure."""
    if kind in ("max_words", "min_words"):
        counts, n = words_both(text), values["n"]
        low, high = max(counts) <= 0.9 * n, min(counts) >= 1.1 * n
        if kind == "max_words":
            return True if low else False if high else None
        return True if high else False if low else None
    if kind in ("max_sentences", "min_sentences"):
        s, n = n_sentences(text), values["n"]
        if kind == "max_sentences":
            return True if s <= n - 1 else False if s >= n + 2 else None
        return True if s >= n + 1 else False if s <= n - 2 else None
    if kind == "bullets":
        ours, theirs = bullets_both(text)
        return None if ours != theirs else ours == values["n"]
    if kind == "paragraphs":
        return len(paragraphs(text)) == values["n"]
    if kind in ("include", "avoid"):
        counts = [keyword_counts(w, text) for w in values["w"].split(", ")]
        if any((a == 0) != (b == 0) for a, b in counts):
            return None
        present = [a > 0 for a, _ in counts]
        return all(present) if kind == "include" else not any(present)
    if kind == "repeat_word":
        counts, n = keyword_counts(values["w"], text), values["n"]
        return True if min(counts) >= n else False if max(counts) < n else None
    if kind == "highlight":
        return len(HIGHLIGHT.findall(text)) >= values["n"]
    if kind == "postscript":
        if satisfied(kind, values, text):
            return True
        return False if "P.S." not in text and "p.s." not in text.lower() else None
    if kind == "lowercase":
        return text == text.lower() and text != text.upper()
    if kind == "uppercase":
        return text == text.upper() and text != text.lower()
    return satisfied(kind, values, text)


def valid_pair(constraints: list, chosen: str, rejected: str, broken: str | None) -> bool:
    """Chosen meets every constraint; rejected breaks exactly `broken` (or nothing, for symmetric pairs)."""
    if chosen == rejected:
        return False
    for kind, values in constraints:
        if verdict(kind, values, chosen) is not True:
            return False
        if verdict(kind, values, rejected) is not (kind != broken):
            return False
    return True


# ---------------------------------------------------------------- answer changes

def plain(text: str) -> bool:
    return "```" not in text and not MARKUP.search(text)


def sentence_spans(text: str) -> list[tuple[int, int]]:
    spans, start = [], 0
    for match in SENTENCE_END.finditer(text):
        while start < match.end() and text[start].isspace():
            start += 1
        if start < match.end():
            spans.append((start, match.end()))
        start = match.end()
    return spans


def tidy(text: str) -> str:
    text = re.sub(r"[ \t]+\n", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def without_span(text: str, span: tuple[int, int]) -> str:
    start, end = span
    return tidy(text[:start] + text[end:].lstrip(" \t"))


def first_sentences(text: str, spans: list[tuple[int, int]], k: int) -> str:
    return tidy(text[:spans[k - 1][1]])


def deletion_pair(kind: str, question: str, answer: str, rng: random.Random, prefer_longer: bool | None):
    """(constraint values, chosen, rejected) for a deletion kind, or None."""
    if kind == "bullets":
        if "```" in answer:
            return None
        lines = answer.split("\n")
        items = [i for i, line in enumerate(lines) if BULLET.match(line)]
        if not 3 <= len(items) <= 12 or len(set(bullets_both(answer))) != 1:
            return None
        drop = rng.choice(items)
        shorter = tidy("\n".join(line for i, line in enumerate(lines) if i != drop))
        longer_first = prefer_longer if prefer_longer is not None else rng.random() < 0.5
        if longer_first:
            return {"n": len(items)}, answer, shorter
        return {"n": len(items) - 1}, shorter, answer
    if not plain(answer):
        return None
    spans = sentence_spans(answer)
    if kind == "paragraphs":
        parts = paragraphs(answer)
        if not 3 <= len(parts) <= 7:
            return None
        join = rng.randrange(len(parts) - 1)
        merged = parts[:join] + [parts[join].rstrip() + " " + parts[join + 1].lstrip()] + parts[join + 2:]
        merged_text = "\n\n".join(p.strip() for p in merged)
        original = "\n\n".join(p.strip() for p in parts)
        longer_first = prefer_longer if prefer_longer is not None else rng.random() < 0.5
        if longer_first:
            return {"n": len(parts)}, original, merged_text
        return {"n": len(parts) - 1}, merged_text, original
    if kind in ("include", "avoid", "repeat_word"):
        if len(spans) < 3:
            return None
        sentence_of = lambda w: [i for i, (a, b) in enumerate(spans) if occurrences(w, answer[a:b])]
        if kind == "repeat_word":
            pool = [w for w in content_words(answer)
                    if 2 <= occurrences(w, answer) <= 6 and len(set(keyword_counts(w, answer))) == 1
                    and len(sentence_of(w)) >= 2]
            if not pool:
                return None
            word = rng.choice(pool)
            shorter = without_span(answer, spans[rng.choice(sentence_of(word))])
            return {"w": word, "n": occurrences(word, answer)}, answer, shorter
        pool = [w for w in content_words(answer)
                if keyword_counts(w, answer) == (1, 1) and not question.lower().count(w)
                and sentence_of(w)]
        if not pool:
            return None
        word = rng.choice(pool)
        shorter = without_span(answer, spans[sentence_of(word)[0]])
        if kind == "include":
            return {"w": word}, answer, shorter
        return {"w": word}, shorter, answer
    if kind in ("min_words", "max_words", "min_sentences", "max_sentences"):
        total = len(spans)
        if total < 4 or n_sentences(answer) != total:
            return None
        if kind.endswith("sentences"):
            k = rng.randint(1, total - 3)
            short = first_sentences(answer, spans, k)
            if n_sentences(short) != k:
                return None
            if kind == "max_sentences":
                return {"n": k + 1}, short, answer
            return {"n": k + 2}, answer, short
        options = []
        for k in range(1, total):
            short = first_sentences(answer, spans, k)
            low, high = max(words_both(short)) / 0.9, min(words_both(answer)) / 1.1
            if max(words_both(short)) >= 10 and low <= high:
                options.append((k, short, low, high))
        if not options:
            return None
        k, short, low, high = rng.choice(options)
        step = 10 if high >= 100 else 5
        n = math.ceil(low / step) * step if kind == "max_words" else math.floor(high / step) * step
        if not low <= n <= high or n <= 0:
            return None
        if kind == "max_words":
            return {"n": n}, short, answer
        return {"n": n}, answer, short
    raise ValueError(kind)


def near_miss(kind: str, original: str, edited: str) -> str | None:
    """The edit done in part: what experiment 3 writes when it tries and fails."""
    if kind == "quotes":
        return '"' + original.strip()
    parts = paragraphs(edited)
    if kind == "lowercase":
        near = "\n\n".join(p[:1].upper() + p[1:] for p in parts)
    elif kind == "uppercase":
        originals = paragraphs(original)
        if len(parts) >= 2 and len(originals) == len(parts):
            near = "\n\n".join(parts[:-1] + [originals[-1]])
        else:
            words = original.split(" ")
            half = len(words) // 2
            near = " ".join([w.upper() for w in words[:half]] + words[half:])
    else:
        raise ValueError(kind)
    return near if near not in (original, edited) else None


def apply_edit(kind: str, text: str, values: dict) -> str | None:
    """The same edit on another answer (for double pairs)."""
    if "```" in text:
        return None
    if kind == "lowercase":
        return text.lower()
    if kind == "uppercase":
        return text.upper() if n_words(text) <= 250 else None
    if kind == "no_commas":
        return text.replace(",", "") if text.count(",") <= 20 else None
    if kind == "closing":
        return f"{text.rstrip()}\n\n{values['s']}"
    if kind == "quotes":
        return f'"{text.strip()}"' if '"' not in text else None
    if kind == "postscript":
        return f"{text.rstrip()}\n\n{values['ps']}"
    raise ValueError(kind)


# ---------------------------------------------------------------- one pair

def request(question: str, constraints: list, rng: random.Random, forbidden: set) -> str | None:
    """The question with the constraint sentences, placed as in experiment 3."""
    if not constraints:
        return question
    ordered = sorted(constraints, key=lambda c: c[0] == "closing")  # nothing may follow a closing line
    for _ in range(10):
        text = " ".join(wordings.sentence(kind, {k: v for k, v in values.items() if k != "ps"}, rng)
                        for kind, values in ordered)
        if not word_ngrams(text, TEMPLATE_NGRAM) & forbidden:
            break
    else:
        return None
    gap = rng.choice([" ", " ", "\n", "\n\n"]) if question.rstrip()[-1:] in ".?!" else "\n\n"
    first = rng.random() < 0.2 and ordered[-1][0] != "closing"
    return f"{text}{gap}{question}" if first else f"{question.rstrip()}{gap}{text}"


def build_pair(plan: dict, question: str, answer: str, rng: random.Random):
    """(constraints, chosen, rejected, broken) for a planned pair, or None if this answer does not fit."""
    kind, shape = plan["kind"], plan["shape"]
    if shape in ("edit", "symmetric"):
        edited = edit_answer(kind, answer, rng, upper_words=250)
        if edited is None:
            return None
        text, values = edited
        if kind == "postscript":
            values = {"ps": text[len(answer.rstrip()):].strip()}
        if shape == "symmetric":
            return [], answer, text, None
        if plan.get("near"):
            near = near_miss(kind, answer, text)
            return None if near is None else ([(kind, values)], text, near, kind)
        return [(kind, values)], text, answer, kind
    if shape == "deletion":
        made = deletion_pair(kind, question, answer, rng, plan.get("prefer_longer"))
        if made is None:
            return None
        values, chosen, rejected = made
        return [(kind, values)], chosen, rejected, kind
    if shape == "double":
        made = deletion_pair(kind, question, answer, rng, plan.get("prefer_longer"))
        if made is None:
            return None
        values, keep, drop = made
        edit = plan["edit"]
        edit_values = {}
        if edit == "closing":
            edit_values = {"s": rng.choice(CLOSINGS)}
        elif edit == "postscript":
            edit_values = {"ps": "P.S. " + rng.choice(CLOSINGS)}
        chosen, other = apply_edit(edit, keep, edit_values), apply_edit(edit, drop, edit_values)
        if chosen is None or other is None:
            return None
        constraints = [(kind, values), (edit, edit_values)]
        if plan["break"] == "edit":
            return constraints, chosen, keep, edit
        return constraints, chosen, other, kind
    raise ValueError(shape)


# ---------------------------------------------------------------- the whole set

class Planner:
    """Decides the next pair: kinds evenly, and the preferred answer longer half of the time."""

    def __init__(self, total: int, double_share: float, symmetric_share: float, rng: random.Random):
        self.rng = rng
        doubles = round(total * double_share)
        singles = total - doubles
        per_kind = singles // len(KINDS)
        self.left = Counter({kind: per_kind for kind in KINDS})
        for kind in KINDS[: singles - per_kind * len(KINDS)]:
            self.left[kind] += 1
        self.left["double"] = doubles
        self.symmetric_share = symmetric_share
        self.done = Counter()
        self.longer = 0
        self.shorter = 0

    def finished(self) -> bool:
        return sum(self.left.values()) == 0

    def want_longer(self) -> bool:
        return self.longer <= self.shorter

    def plans(self):
        """Candidate plans for one conversation, most wanted first."""
        open_kinds = [k for k in KINDS if self.left[k] > 0]
        self.rng.shuffle(open_kinds)
        if self.left["double"] > 0 and self.rng.random() < self.left["double"] / sum(self.left.values()):
            # Breaking the edit leaves the unedited, usually shorter, answer as the rejected one.
            # Breaking a constraint that prefers the shortened answer does the opposite.
            if self.want_longer():
                kind, broken = self.rng.choice(DOUBLE_KINDS), "edit"
            else:
                kind, broken = self.rng.choice(SHORTER_PREFERRED), "constraint"
            yield {"shape": "double", "kind": kind, "edit": self.rng.choice(COMBINABLE_EDITS),
                   "break": broken, "prefer_longer": self.want_longer()}
        for kind in open_kinds:
            if kind in EDIT_KINDS:
                done_kind = self.done[kind] + self.done[f"{kind}:symmetric"]
                quota = done_kind + self.left[kind]
                need_symmetric = self.done[f"{kind}:symmetric"] < math.ceil(self.symmetric_share * quota)
                room_symmetric = self.done[f"{kind}:symmetric"] < quota // 2
                # Edited answers are usually the longer ones; a symmetric pair prefers the shorter.
                # Extra symmetric pairs only when the other levers are not keeping up.
                behind = self.longer - self.shorter > 0.02 * (self.longer + self.shorter) + 5
                symmetric = need_symmetric or (room_symmetric and behind)
                if symmetric:
                    yield {"shape": "symmetric", "kind": kind}
                else:
                    yield {"shape": "edit", "kind": kind,
                           "near": kind in NEAR_MISS_KINDS and self.rng.random() < 0.5}
            else:
                yield {"shape": "deletion", "kind": kind, "prefer_longer": self.want_longer()}

    def record(self, plan: dict, chosen_tokens: int, rejected_tokens: int) -> None:
        kind = plan["kind"]
        if plan["shape"] == "double":
            self.left["double"] -= 1
            self.done["double"] += 1
        else:
            self.left[kind] -= 1
            self.done[f"{kind}:symmetric" if plan["shape"] == "symmetric" else kind] += 1
        if chosen_tokens > rejected_tokens:
            self.longer += 1
        elif chosen_tokens < rejected_tokens:
            self.shorter += 1


def make_pairs(conversations, total: int, rng: random.Random, tokenizer, tokens: ChatTokens,
               forbidden: set, leak_ngrams: set, leak_words: int,
               double_share: float = 0.25, symmetric_share: float = 0.25):
    """Pairs from (key, question, answer) triples, in the order they are visited."""
    planner = Planner(total, double_share, symmetric_share, rng)
    pairs, counts = [], Counter()
    for key, question, answer in conversations:
        if planner.finished():
            break
        counts["conversations visited"] += 1
        pair_rng = random.Random(f"{rng.random()}:{key}")
        for plan in planner.plans():
            built = build_pair(plan, question, answer, pair_rng)
            if built is None:
                continue
            constraints, chosen, rejected, broken = built
            if not valid_pair(constraints, chosen, rejected, broken):
                counts["rejected: check failed"] += 1
                continue
            prompt = request(question, constraints, pair_rng, forbidden)
            if prompt is None:
                counts["rejected: wording close to IFEval"] += 1
                continue
            if leak_ngrams and word_ngrams(prompt, leak_words) & leak_ngrams:
                counts["rejected: request overlaps IFEval"] += 1
                break
            try:
                rows = [render_conversation([{"role": "user", "content": prompt},
                                             {"role": "assistant", "content": text}], tokenizer, tokens)
                        for text in (chosen, rejected)]
            except InvalidConversation:
                counts["rejected: invalid conversation"] += 1
                break
            answer_tokens = [sum(mask) for _, mask in rows]
            if max(answer_tokens) > MAX_ANSWER_TOKENS:
                counts["rejected: answer too long"] += 1
                break
            planner.record(plan, answer_tokens[0], answer_tokens[1])
            pairs.append({"key": key, "shape": plan["shape"], "kind": plan["kind"],
                          "near_miss": bool(plan.get("near")),
                          "constraints": [[k, {n: v for n, v in values.items()}] for k, values in constraints],
                          "broken": broken, "prompt": prompt, "chosen": chosen, "rejected": rejected,
                          "chosen_tokens": answer_tokens[0], "rejected_tokens": answer_tokens[1]})
            break
    counts["pairs"] = len(pairs)
    return pairs, counts, planner


def summary(pairs: list[dict]) -> dict:
    shapes = Counter(p["shape"] for p in pairs)
    kinds = Counter(p["kind"] if p["shape"] != "symmetric" else f"{p['kind']} (symmetric)" for p in pairs)
    longer = sum(p["chosen_tokens"] > p["rejected_tokens"] for p in pairs)
    shorter = sum(p["chosen_tokens"] < p["rejected_tokens"] for p in pairs)
    edits = sum(1 for p in pairs if p["kind"] in EDIT_KINDS and p["shape"] in ("edit", "symmetric"))
    return {
        "pairs": len(pairs),
        "shapes": dict(sorted(shapes.items())),
        "kinds": dict(sorted(kinds.items())),
        "symmetric_share_of_edit_pairs": shapes["symmetric"] / edits if edits else 0.0,
        "near_misses": sum(p.get("near_miss", False) for p in pairs),
        "chosen_longer_share": longer / (longer + shorter) if longer + shorter else 0.5,
        "mean_chosen_tokens": sum(p["chosen_tokens"] for p in pairs) / max(1, len(pairs)),
        "mean_rejected_tokens": sum(p["rejected_tokens"] for p in pairs) / max(1, len(pairs)),
    }


def first_turns(source: Path, split: str, tokenizer, tokens: ChatTokens, order_seed: int):
    """(key, question, answer) of each conversation's first exchange, in a seeded order."""
    data = ConversationSplit(source, split)
    index = [json.loads(line) for line in (source / "index.jsonl").read_text().splitlines()]
    keys = [row["key"] for row in index if row["split"] == split]
    if len(keys) != len(data):
        raise SystemExit(f"index.jsonl and the {split} split do not agree")
    order = list(range(len(data)))
    random.Random(order_seed).shuffle(order)
    for i in order:
        ids, _ = data[i]
        turns = decode_conversation(ids.tolist(), tokenizer, tokens)
        if len(turns) >= 2 and turns[0]["role"] == "user" and turns[1]["role"] == "assistant":
            yield keys[i], turns[0]["content"], turns[1]["content"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, required=True, help="Dataset written by sft.prepare")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--train-pairs", type=int, default=16_000)
    parser.add_argument("--dev-pairs", type=int, default=600)
    parser.add_argument("--double-share", type=float, default=0.25)
    parser.add_argument("--symmetric-share", type=float, default=0.25,
                        help="Smallest share of symmetric pairs among the edit pairs of each kind")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--tokenizer-dir", type=Path, default=Path("baselines/validation"))
    args = parser.parse_args(argv)
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        parser.error(f"{args.out_dir} is not empty")

    from datasets import load_dataset
    from tokenizer_utils import load_fixed_nanochat_tokenizer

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
    args.out_dir.mkdir(parents=True, exist_ok=True)
    report = {}
    for split, total, offset in (("train", args.train_pairs, 0), ("dev", args.dev_pairs, 1)):
        rng = random.Random(f"{args.seed}:{split}")
        pairs, counts, planner = make_pairs(
            first_turns(args.source, split, tokenizer, tokens, args.seed + offset), total, rng,
            tokenizer, tokens, forbidden, leak_ngrams, leak["ngram_words"],
            args.double_share, args.symmetric_share)
        if not planner.finished():
            print(f"warning: {split} is short of pairs: {dict(+planner.left)}", file=sys.stderr)
        with (args.out_dir / f"{split}.jsonl").open("w", newline="\n") as handle:
            for pair in pairs:
                handle.write(json.dumps(pair) + "\n")
        report[split] = {**summary(pairs), "counts": dict(sorted(counts.items())),
                         "missing": dict(+planner.left)}
    manifest = {
        "source_manifest_sha256": sha256_file(args.source / "manifest.json"),
        "dataset_revision": source.get("dataset_revision"),
        "leak_check_revision": source.get("leak_check_revision"),
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "template_ngram": TEMPLATE_NGRAM, "leak_ngram_words": leak["ngram_words"],
        "max_answer_tokens": MAX_ANSWER_TOKENS, **report,
        "files": {name: sha256_file(args.out_dir / name) for name in ("train.jsonl", "dev.jsonl")},
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: {x: y for x, y in v.items() if x != "kinds"} for k, v in report.items()}, indent=2))
    problems = [f"{split}: short of pairs {report[split]['missing']}" for split in report if report[split]["missing"]]
    if abs(report["train"]["chosen_longer_share"] - 0.5) > 0.02:
        problems.append(f"train: preferred answer longer in {report['train']['chosen_longer_share']:.3f} of pairs")
    if problems:
        raise SystemExit("The pair set does not meet Amendment 6: " + "; ".join(problems))


if __name__ == "__main__":
    main()
