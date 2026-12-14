"""Benchmark questions and held-out conversations never enter new SFT data."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tokenizers import Tokenizer

from sft.leakage import BENCHMARKS, LeakFilter, build_filter
from sft.prepare import select_conversations

TOKENIZER = Tokenizer.from_file(str(ROOT / "baselines/validation/tokenizer.json"))
QUESTION = "Which gas do plants take in from the air to make their own food?"
FILTER = LeakFilter({"arc_easy": [QUESTION, "What melts ice fastest?"]}, 8, ["How do I bake a rye bread?"])


def chat(user: str, answer: str = "Here is an answer.") -> list[dict]:
    return [{"role": "user", "content": user}, {"role": "assistant", "content": answer}]


class LeakFilterTest(unittest.TestCase):
    def test_benchmark_text_is_found_in_any_turn(self):
        self.assertEqual(FILTER(chat(f"Q: {QUESTION.upper()} Options: A, B")), "overlaps arc_easy")
        self.assertEqual(FILTER(chat("Quiz me.", f"Sure: {QUESTION}")), "overlaps arc_easy")

    def test_short_questions_are_matched_whole(self):
        self.assertEqual(FILTER(chat("Tell me: what melts ice fastest?")), "overlaps arc_easy")
        self.assertIsNone(FILTER(chat("What melts ice?")))

    def test_held_out_question_is_rejected_and_others_pass(self):
        self.assertEqual(FILTER(chat("how do I bake a  rye bread")), "overlaps our dev or test split")
        self.assertIsNone(FILTER(chat("How do I bake a white bread at home?")))

    def test_prepare_counts_the_reason_and_keeps_the_rest(self):
        recipe = {"subsets": {"a": 5}, "dev_fraction": 0.0, "max_tokens": 2048, "seed": 1,
                  "leak_check": {"ngram_words": 13}}
        splits, _, stats = select_conversations({"a": [chat(QUESTION), chat("Name a colour.")]}, recipe,
                                                TOKENIZER, ["unrelated"], FILTER)
        self.assertEqual(stats["a"]["overlaps arc_easy"], 1)
        self.assertEqual(len(splits["train"]), 1)

    def test_old_recipes_need_no_filter(self):
        self.assertIsNone(build_filter({"name": "e0"}, TOKENIZER))

    def test_revisions_match_the_evaluator(self):
        source = (ROOT / "scripts/evaluate.py").read_text()
        for repo, _, _, revision, _ in BENCHMARKS.values():
            self.assertIn(f'("{repo}", "{revision}")', source)


if __name__ == "__main__":
    unittest.main()
