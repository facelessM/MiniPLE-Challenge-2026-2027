"""Keep benchmark questions and our own held-out conversations out of new SFT data.

sft.prepare always checks IFEval. A recipe that draws on other sources needs more:
a general instruction dataset can contain the multiple-choice questions we
score, or the conversations that an earlier recipe holds out as dev or test.

    "benchmark_check": {"ngram_words": 8}
    "held_out_data": "data/sft/e0_smoltalk"
"""
from __future__ import annotations

from pathlib import Path
import re

WORD = re.compile(r"[a-z0-9]+")

# Same datasets and revisions as scripts/evaluate.py, with the split that lm_eval scores.
BENCHMARKS = {
    "hellaswag": ("Rowan/hellaswag", None, "validation", "218ec52e09a7e7462a5400043bb9a69a41d06b76", ("ctx",)),
    "piqa": ("baber/piqa", None, "validation", "142f6d7367fd9877f0fb3b5734ea6a545f54cdd1",
             ("goal", "sol1", "sol2")),
    "arc_easy": ("allenai/ai2_arc", "ARC-Easy", "test", "210d026faf9955653af8916fad021475a3f00453",
                 ("question",)),
    "arc_challenge": ("allenai/ai2_arc", "ARC-Challenge", "test", "210d026faf9955653af8916fad021475a3f00453",
                      ("question",)),
}


def words(text: str) -> tuple[str, ...]:
    return tuple(WORD.findall(text.lower()))


class LeakFilter:
    """Reason to reject a conversation, or None."""

    def __init__(self, benchmark_texts: dict[str, list[str]], ngram: int, held_out_questions: list[str]):
        self.ngram = ngram
        # Texts shorter than the n-gram are matched whole, from 4 words up.
        self.spans = {}
        self.short = {}
        for name, texts in benchmark_texts.items():
            rows = [words(t) for t in texts]
            self.spans[name] = {w[i:i + ngram] for w in rows for i in range(len(w) - ngram + 1)}
            self.short[name] = {w for w in rows if 4 <= len(w) < ngram}
        self.held_out = {words(q) for q in held_out_questions}

    def __call__(self, turns: list[dict]) -> str | None:
        if any(words(t["content"]) in self.held_out for t in turns if t["role"] == "user" and len(words(t["content"])) >= 4):
            return "overlaps our dev or test split"
        for turn in turns:
            text = words(turn["content"])
            for name in self.spans:
                if any(text[i:i + self.ngram] in self.spans[name] for i in range(len(text) - self.ngram + 1)):
                    return f"overlaps {name}"
                if self.short[name] and any(text[i:i + n] in self.short[name]
                                            for n in range(4, self.ngram) for i in range(len(text) - n + 1)):
                    return f"overlaps {name}"
        return None


def build_filter(recipe: dict, tokenizer) -> LeakFilter | None:
    if "benchmark_check" not in recipe and "held_out_data" not in recipe:
        return None
    texts, questions = {}, []
    if "benchmark_check" in recipe:
        from datasets import load_dataset
        for name, (repo, config, split, revision, fields) in BENCHMARKS.items():
            rows = load_dataset(repo, config, split=split, revision=revision)
            texts[name] = [row[field] for row in rows for field in fields]
    if "held_out_data" in recipe:
        from sft.add_constraints import decode_conversation
        from sft.chat import ChatTokens
        from sft.data import ConversationSplit
        tokens = ChatTokens.from_tokenizer(tokenizer)
        for name in ("dev", "test"):
            split = ConversationSplit(Path(recipe["held_out_data"]), name)
            for i in range(len(split)):
                turns = decode_conversation(split[i][0].tolist(), tokenizer, tokens)
                questions += [t["content"] for t in turns if t["role"] == "user"]
    return LeakFilter(texts, recipe.get("benchmark_check", {}).get("ngram_words", 8), questions)
