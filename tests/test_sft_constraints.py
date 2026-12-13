"""Constraint examples: every stated constraint holds, dev/test stay untouched, turns round-trip."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import random
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tokenizers import Tokenizer

from sft import add_constraints
from sft.add_constraints import (CLOSINGS, TEMPLATES, constrain_turn, decode_conversation,
                                 describe_answer, edit_answer, satisfied)
from sft.chat import ChatTokens, render_conversation
from sft.data import ConversationSplit, write_split
from sft.prepare import conversation_key, sha256_file, split_summary

TOKENIZER = Tokenizer.from_file(str(ROOT / "baselines/validation/tokenizer.json"))
TOKENS = ChatTokens.from_tokenizer(TOKENIZER)
QUESTION = "How should a beginner prepare the garden before spring arrives?"
PLAIN = ("Start with the garden soil. Remove the weeds and loosen the surface with a small fork.\n\n"
         "Then mix compost into the garden beds. Water the plants gently, and wait a week before planting. "
         "Seeds need warm soil, so check the temperature every morning and keep the garden covered at night.")
BULLETED = "Useful tools:\n\n- a spade\n- a rake\n- a watering can"


class ConstraintTest(unittest.TestCase):
    def test_every_kind_is_produced_and_holds(self):
        for kind in TEMPLATES:
            answer, values = PLAIN if kind != "bullets" else BULLETED, None
            rng = random.Random(0)
            if kind in add_constraints.EDITS:
                answer, values = edit_answer(kind, answer, rng)
            else:
                values = describe_answer(kind, QUESTION, answer, rng)
            self.assertIsNotNone(values, kind)
            self.assertTrue(satisfied(kind, values, answer), kind)

    def test_checks_reject_answers_that_break_the_constraint(self):
        broken = {"max_words": {"n": 5}, "min_words": {"n": 500}, "max_sentences": {"n": 1},
                  "paragraphs": {"n": 5}, "bullets": {"n": 2}, "include": {"w": "soil, rocket"},
                  "avoid": {"w": "compost"}, "repeat_word": {"w": "compost", "n": 2}, "lowercase": {},
                  "uppercase": {}, "closing": {"s": CLOSINGS[0]}, "quotes": {}}
        self.assertEqual(set(broken), set(TEMPLATES))
        for kind, values in broken.items():
            self.assertFalse(satisfied(kind, values, PLAIN), kind)

    def test_wording_shared_with_the_benchmark_is_refused(self):
        forbidden = set().union(*(add_constraints.word_ngrams(t.replace("{n}", str(n)), 5)
                                  for t in sum(TEMPLATES.values(), []) for n in range(500)))
        counts = Counter()
        kept = [constrain_turn(QUESTION, PLAIN, random.Random(i), forbidden, counts) for i in range(50)]
        self.assertGreater(counts["rejected: wording close to IFEval"], 0)
        for question, _, _ in filter(None, kept):
            self.assertFalse(add_constraints.word_ngrams(question.replace(QUESTION, ""), 5) & forbidden)


class DatasetTest(unittest.TestCase):
    def test_only_train_changes_and_every_row_is_valid(self):
        conversations = [[{"role": "user", "content": f"{QUESTION} Case {i}."},
                          {"role": "assistant", "content": PLAIN},
                          {"role": "user", "content": "Which tools do I need?"},
                          {"role": "assistant", "content": BULLETED}] for i in range(40)]
        rendered = [render_conversation(c, TOKENIZER, TOKENS) for c in conversations]
        self.assertEqual(decode_conversation(rendered[0][0], TOKENIZER, TOKENS), conversations[0])
        with tempfile.TemporaryDirectory() as tmp:
            source, out = Path(tmp) / "source", Path(tmp) / "out"
            source.mkdir()
            splits = {"train": rendered[:30], "dev": rendered[30:35], "test": rendered[35:]}
            for name, rows in splits.items():
                write_split(source, name, rows)
            names = ["train"] * 30 + ["dev"] * 5 + ["test"] * 5
            (source / "index.jsonl").write_text("".join(
                json.dumps({"split": s, "key": conversation_key(c)}) + "\n" for s, c in zip(names, conversations)))
            files = {p.name: sha256_file(p) for p in source.iterdir()}
            (source / "manifest.json").write_text(json.dumps({
                "recipe": {"max_tokens": 2048, "leak_check": {"dataset": "x", "ngram_words": 13}},
                "dataset_revision": "a", "leak_check_revision": "b", "tokenizer_sha256": "c",
                **{n: split_summary(r) for n, r in splits.items()}, "files": files}))
            with mock.patch("datasets.load_dataset", return_value={"prompt": ["Write a haiku."]}):
                add_constraints.main(["--source", str(source), "--out-dir", str(out), "--fraction", "1"])
            for name in files:
                same = sha256_file(out / name) == files[name]
                self.assertEqual(same, name.startswith(("dev_", "test_")), name)
            manifest = json.loads((out / "manifest.json").read_text())
            self.assertEqual(manifest["train"]["conversations"], 30)
            self.assertGreater(manifest["constraints"]["counts"]["constrained turns"], 30)
            train = ConversationSplit(out, "train")
            for i in range(len(train)):
                ids, mask = (part.tolist() for part in train[i])
                turns = decode_conversation(ids, TOKENIZER, TOKENS)
                self.assertEqual(render_conversation(turns, TOKENIZER, TOKENS), (ids, mask))


if __name__ == "__main__":
    unittest.main()
