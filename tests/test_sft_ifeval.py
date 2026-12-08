"""The IFEval adapter end to end on two local prompts and a tiny model.

Skipped when lm-evaluation-harness and its IFEval dependencies are not installed.
"""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import sys
import tempfile
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

try:
    import lm_eval.tasks.ifeval.utils  # noqa: F401  (also checks langdetect and nltk data)
    HARNESS = True
except Exception:
    HARNESS = False

DOCS = [
    {"key": 1, "prompt": "Describe the sea. Your entire response should be in lowercase letters.",
     "instruction_id_list": ["change_case:english_lowercase"], "kwargs": [{}]},
    {"key": 2, "prompt": "Name two colours without using any commas.",
     "instruction_id_list": ["punctuation:no_comma"], "kwargs": [{}]},
]


class FrozenSplitTest(unittest.TestCase):
    def test_split_is_disjoint_complete_and_seeded(self):
        from sft.ifeval_split import split_rows
        rows = [{"key": k, "instruction_id_list": ["a"] if k % 2 else ["a", "b"]} for k in range(50)]
        first = split_rows(rows, 20, seed=7)
        self.assertEqual(first, split_rows(rows, 20, seed=7))
        self.assertNotEqual(first, split_rows(rows, 20, seed=8))
        self.assertEqual(len(first["dev"]["keys"]), 20)
        self.assertEqual(sorted(first["dev"]["keys"] + first["test"]["keys"]), list(range(50)))
        self.assertEqual(first["dev"]["instruction_types"]["a"] + first["test"]["instruction_types"]["a"], 50)

    def test_committed_split_matches_the_data_recipe(self):
        frozen = json.loads((ROOT / "sft/ifeval_split.json").read_text())
        recipe = json.loads((ROOT / "sft/recipes/e0_smoltalk.json").read_text())
        self.assertEqual(frozen["revision"], recipe["leak_check"]["revision"])
        dev, test = frozen["dev"], frozen["test"]
        self.assertEqual(len(dev["keys"]) + len(test["keys"]), frozen["prompts"])
        self.assertFalse(set(dev["keys"]) & set(test["keys"]))
        self.assertFalse(set(dev["indices"]) & set(test["indices"]))
        self.assertEqual(sorted(dev["indices"] + test["indices"]), list(range(frozen["prompts"])))


@unittest.skipUnless(HARNESS, "lm-evaluation-harness with IFEval dependencies is not installed")
class IFEvalAdapterTest(unittest.TestCase):
    def test_every_prompt_is_answered_and_scored(self):
        from sft.ifeval import build_harness_model, run_ifeval
        from tests.test_sft_train import tiny_model

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            model = tiny_model()
            torch.save({"model": model.state_dict(), "model_config": asdict(model.cfg), "step": 0},
                       tmp / "tiny.pt")
            data = tmp / "ifeval.jsonl"
            data.write_text("".join(json.dumps(doc) + "\n" for doc in DOCS))

            harness = build_harness_model(tmp / "tiny.pt", ROOT / "baselines/validation", 8)
            results, samples = run_ifeval(
                harness, dataset_kwargs={"dataset_path": "json",
                                         "dataset_kwargs": {"data_files": {"train": str(data)}}})

        self.assertEqual(harness.stats["answers"], 2)
        self.assertEqual(sorted(s["key"] for s in samples), [1, 2])
        self.assertTrue(all(isinstance(s["response"], str) for s in samples))
        for metric in ("prompt_level_strict_acc,none", "inst_level_strict_acc,none"):
            self.assertIn(metric, results)

    def test_indices_select_only_those_prompts(self):
        from sft.ifeval import build_harness_model, run_ifeval
        from tests.test_sft_train import tiny_model

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            model = tiny_model()
            torch.save({"model": model.state_dict(), "model_config": asdict(model.cfg), "step": 0},
                       tmp / "tiny.pt")
            data = tmp / "ifeval.jsonl"
            data.write_text("".join(json.dumps(doc) + "\n" for doc in DOCS))
            harness = build_harness_model(tmp / "tiny.pt", ROOT / "baselines/validation", 8)
            _, samples = run_ifeval(
                harness, indices=[1],
                dataset_kwargs={"dataset_path": "json",
                                "dataset_kwargs": {"data_files": {"train": str(data)}}})

        self.assertEqual(harness.stats["answers"], 1)
        self.assertEqual([s["key"] for s in samples], [2])


if __name__ == "__main__":
    unittest.main()
