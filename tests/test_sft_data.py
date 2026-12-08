"""SFT data: selection rules, storage, batching and the one-token shift."""
from __future__ import annotations

from pathlib import Path
import sys
import json
import tempfile
import unittest
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tokenizers import Tokenizer

from sft.data import ConversationSplit, collate, make_batches, write_split
from sft import prepare
from sft.prepare import select_conversations

TOKENIZER = Tokenizer.from_file(str(ROOT / "baselines/validation/tokenizer.json"))
LEAK = "Write a short poem about the sea and make sure every line starts with the letter S please"


def chat(question, answer):
    return [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]


def recipe(test_fraction=0.0, **subsets):
    return {"subsets": subsets, "seed": 1, "dev_fraction": 0.3, "test_fraction": test_fraction,
            "max_tokens": 64, "leak_check": {"ngram_words": 13}}


class SelectionTest(unittest.TestCase):
    def rows(self):
        return [chat(f"Question number {i}?", f"Answer {i}.") for i in range(40)] + [
            chat("Question number 3?", "Answer 3."),          # duplicate
            chat("QUESTION   number 3?", "answer 3."),         # duplicate after normalising
            [{"role": "assistant", "content": "no user"}],     # invalid
            chat(LEAK, "Sea sand sun."),                       # overlaps the test prompts
            chat("long " * 100, "too long"),                   # longer than max_tokens
        ]

    def test_filters_are_applied_and_counted(self):
        splits, index, stats = select_conversations(
            {"a": self.rows()}, recipe(a=1000), TOKENIZER, [LEAK])
        train, dev = splits["train"], splits["dev"]
        counts = stats["a"]
        self.assertEqual(counts["read"], 45)
        self.assertEqual(counts["duplicate"], 2)
        self.assertEqual(counts["overlaps IFEval"], 1)
        self.assertEqual(counts["longer than context"], 1)
        self.assertEqual(sum(v for k, v in counts.items() if k.startswith("invalid")), 1)
        self.assertEqual(len(train) + len(dev), 40)
        self.assertEqual(len({row["key"] for row in index}), 40)
        self.assertTrue(all(len(ids) <= 64 for ids, _ in train + dev))
        self.assertEqual(splits["test"], [])

    def test_train_dev_and_test_are_disjoint_and_stable(self):
        rows = [chat(f"Question number {i}?", f"Answer {i}.") for i in range(200)]
        splits, index, _ = select_conversations({"a": rows}, recipe(0.3, a=200), TOKENIZER, [LEAK])
        keys = {name: {row["key"] for row in index if row["split"] == name}
                for name in ("train", "dev", "test")}
        self.assertTrue(all(keys.values()))
        self.assertEqual(sum(len(k) for k in keys.values()), 200)
        self.assertEqual(len(set().union(*keys.values())), 200)
        for name in keys:
            self.assertEqual(len(splits[name]), len(keys[name]))
        # Adding a test split takes conversations from train only: dev is unchanged.
        _, without_test, _ = select_conversations({"a": rows}, recipe(a=200), TOKENIZER, [LEAK])
        self.assertEqual({r["key"] for r in without_test if r["split"] == "dev"}, keys["dev"])
        _, reordered, _ = select_conversations({"a": list(reversed(rows))}, recipe(0.3, a=200),
                                               TOKENIZER, [LEAK])
        self.assertEqual(reordered, index)

    def test_selection_is_deterministic_and_respects_the_count(self):
        first = select_conversations({"a": self.rows()}, recipe(a=10), TOKENIZER, [LEAK])
        second = select_conversations({"a": reversed(self.rows())}, recipe(a=10), TOKENIZER, [LEAK])
        self.assertEqual(len(first[1]), 10)
        self.assertEqual(first[1], second[1])

    def test_duplicates_are_removed_across_subsets(self):
        rows = [chat(f"Question number {i}?", f"Answer {i}.") for i in range(5)]
        _, index, stats = select_conversations({"a": rows, "b": list(rows)}, recipe(a=5, b=5),
                                                TOKENIZER, [LEAK])
        self.assertEqual(len(index), 5)
        self.assertEqual(stats["b"]["duplicate"], 5)


class StorageAndBatchTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.rows = [([1, 2, 3, 4], [0, 0, 1, 1]), ([1, 5, 6], [0, 1, 1]), ([1, 7, 8, 9, 10, 11], [0, 0, 0, 1, 1, 1])]
        write_split(self.dir, "train", self.rows)
        self.split = ConversationSplit(self.dir, "train")

    def tearDown(self):
        self.tmp.cleanup()

    def test_round_trip(self):
        self.assertEqual(len(self.split), 3)
        for (ids, mask), index in zip(self.rows, range(3)):
            got_ids, got_mask = self.split[index]
            self.assertEqual(got_ids.tolist(), ids)
            self.assertEqual(got_mask.tolist(), mask)

    def test_targets_and_mask_are_shifted_by_one_and_padding_is_masked(self):
        inputs, targets, loss_mask = collate(self.split, [1, 0], pad_id=99)
        self.assertEqual(inputs.tolist(), [[1, 5, 99], [1, 2, 3]])
        self.assertEqual(targets.tolist(), [[5, 6, 99], [2, 3, 4]])
        self.assertEqual(loss_mask.tolist(), [[True, True, False], [False, True, True]])

    def test_batches_cover_every_conversation_once_within_budget(self):
        lengths = np.random.default_rng(0).integers(2, 200, size=1000)
        batches = make_batches(lengths, max_tokens=512, seed=3)
        flat = sorted(i for batch in batches for i in batch)
        self.assertEqual(flat, list(range(1000)))
        for batch in batches:
            self.assertLessEqual(max(lengths[i] - 1 for i in batch) * len(batch), 512)
        self.assertEqual(batches, make_batches(lengths, max_tokens=512, seed=3))


class PrepareCommandTest(unittest.TestCase):
    def test_command_writes_splits_index_and_manifest(self):
        rows = [{"messages": chat(f"Question number {i}?", f"Answer {i}.")} for i in range(30)]

        def fake_load_dataset(name, subset=None, split=None, revision=None):
            return {"prompt": [LEAK]} if name == "test/ifeval" else rows

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            recipe_path = tmp / "recipe.json"
            recipe_path.write_text(json.dumps({
                "name": "tiny", "dataset": "test/chat", "revision": None, "subsets": {"a": 20},
                "dev_fraction": 0.2, "test_fraction": 0.2, "max_tokens": 64, "seed": 1,
                "leak_check": {"dataset": "test/ifeval", "revision": None, "ngram_words": 13}}))
            out = tmp / "out"
            argv = ["prepare", "--recipe", str(recipe_path), "--out-dir", str(out),
                    "--tokenizer-dir", str(ROOT / "baselines/validation")]
            with mock.patch.object(sys, "argv", argv), \
                    mock.patch.object(prepare, "resolve_revision", return_value="abc123"), \
                    mock.patch("datasets.load_dataset", fake_load_dataset):
                prepare.main()

            manifest = json.loads((out / "manifest.json").read_text())
            self.assertEqual(manifest["dataset_revision"], "abc123")
            self.assertEqual(sum(manifest[s]["conversations"] for s in ("train", "dev", "test")), 20)
            self.assertEqual(set(manifest["files"]), {
                f"{s}_{f}" for s in ("train", "dev", "test")
                for f in ("tokens.bin", "mask.bin", "offsets.npy")} | {"index.jsonl"})
            for s in ("train", "dev", "test"):
                self.assertEqual(len(ConversationSplit(out, s)), manifest[s]["conversations"])


if __name__ == "__main__":
    unittest.main()
