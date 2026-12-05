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


if __name__ == "__main__":
    unittest.main()
