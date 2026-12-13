"""Evaluation tools of Track E: held-out loss, L2 loss, raw prompts, paired bootstrap, early stop."""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from attention_sinks import FLASH_ATTN_AVAILABLE
from model import MiniPLE, MiniPLEConfig
from sft.compare import compare_ifeval, compare_loss, ratio_bootstrap
from sft.data import ConversationSplit, collate, make_batches, write_split
from sft.generation import ChatGenerator
from sft.heldout_loss import conversation_losses, main as heldout_main, per_token_losses
from sft.train import assistant_loss, evaluate as train_evaluate
from tests.test_sft_train import TOKENIZER, TOKENS, conversations, tiny_model


class HeldOutLossTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        write_split(self.dir, "dev", conversations(9))
        self.split = ConversationSplit(self.dir, "dev")
        self.model = tiny_model().eval()

    def tearDown(self):
        self.tmp.cleanup()

    def test_per_token_losses_average_to_the_training_loss(self):
        inputs, targets, mask = collate(self.split, [0, 4, 8])
        with torch.no_grad():
            losses, rows = per_token_losses(self.model, inputs, targets, mask, chunk=5)
            expected = assistant_loss(self.model, inputs, targets, mask)
        self.assertEqual(len(losses), int(mask.sum()))
        self.assertEqual(rows.tolist(), mask.nonzero(as_tuple=True)[0].tolist())
        torch.testing.assert_close(losses.mean(), expected, rtol=1e-5, atol=1e-5)

    def test_conversation_sums_match_the_dev_loss_of_the_trainer(self):
        device, dtype = torch.device("cpu"), torch.float32
        sums, counts = conversation_losses(self.model, self.split, 64, device, dtype)
        self.assertEqual(counts.tolist(), [int(m[1:].sum()) for _, m in
                                           (self.split[i] for i in range(len(self.split)))])
        batches = make_batches(self.split.lengths, 64, seed=0)
        expected = train_evaluate(self.model, self.split, batches, device, dtype)
        self.assertAlmostEqual(float(sums.sum() / counts.sum()), expected, places=5)
        # One conversation alone gives the same loss as inside a padded batch.
        inputs, targets, mask = collate(self.split, [3])
        with torch.no_grad():
            alone = assistant_loss(self.model, inputs, targets, mask)
        self.assertAlmostEqual(float(sums[3] / counts[3]), float(alone), places=5)

    def test_command_writes_paired_rows_and_never_overwrites_test(self):
        write_split(self.dir, "test", conversations(3))
        with (self.dir / "index.jsonl").open("w") as handle:
            for split, n in (("dev", 9), ("test", 3)):
                for i in range(n):
                    handle.write(json.dumps({"split": split, "key": f"{split}{i}"}) + "\n")
        torch.save({"model": self.model.state_dict(), "model_config": asdict(self.model.cfg), "step": 0},
                   self.dir / "tiny.pt")
        common = ["--checkpoint", str(self.dir / "tiny.pt"), "--data-dir", str(self.dir),
                  "--device", "cpu", "--dtype", "fp32"]
        report = heldout_main([*common, "--split", "dev", "--out", str(self.dir / "dev.json")])
        rows = [json.loads(line) for line in (self.dir / "dev_conversations.jsonl").read_text().splitlines()]
        self.assertEqual([r["key"] for r in rows], [f"dev{i}" for i in range(9)])
        self.assertEqual(sum(r["tokens"] for r in rows), report["assistant_tokens"])
        self.assertAlmostEqual(sum(r["loss_sum"] for r in rows) / report["assistant_tokens"],
                               report["loss"], places=9)

        heldout_main([*common, "--split", "test", "--out", str(self.dir / "test.json")])
        with self.assertRaises(SystemExit):
            heldout_main([*common, "--split", "test", "--out", str(self.dir / "test.json")])


class L2LossTest(unittest.TestCase):
    def test_sft_checkpoint_is_scored_on_the_frozen_stream_with_its_lineage(self):
        sys.path.insert(0, str(ROOT / "scripts"))
        import evaluate_loss
        from sft import evaluate_l2
        from train import MemmapTokenLoader, evaluate

        torch.manual_seed(0)
        cfg = MiniPLEConfig(n_layers=1, d_model=16, d_ff=32, n_heads=1, n_kv_heads=1, head_dim=16,
                            local_window=16, attention_pattern="G", ple_dim=4,
                            attn_backend="sdpa", loss_backend="chunked")
        model = MiniPLE(cfg).eval()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sft.pt"
            torch.save({"model": model.state_dict(), "model_config": asdict(cfg), "step": 7,
                        "sft": {"base_checkpoint_sha256": "abc", "tokens_seen": {"input_tokens": 5}}},
                       path)
            with patch.object(evaluate_loss, "SEQUENCES", 2):
                report = evaluate_l2.main(["--checkpoint", str(path), "--out", str(Path(tmp) / "l2.json"),
                                           "--device", "cpu", "--batch-size", "1"])
            val_path, _ = evaluate_loss.validation_files(ROOT / "baselines/validation")
            loader = MemmapTokenLoader(val_path, 2, 2048, torch.device("cpu"), seed=1387)
            expected = evaluate(model, loader, 2, torch.device("cpu"), torch.float32)
        self.assertAlmostEqual(report["loss"], expected, places=5)
        self.assertEqual(report["lineage"]["kind"], "sft")
        self.assertEqual(report["lineage"]["base_checkpoint_sha256"], "abc")
        self.assertEqual(report["validation_tokens"], 2 * 2048)


class RawPromptTest(unittest.TestCase):
    def test_raw_prompt_is_bos_and_text_without_chat_tokens(self):
        generator = ChatGenerator(tiny_model().eval(), TOKENIZER, max_new_tokens=6)
        prompt = generator.raw_prompt("Write a haiku.")
        self.assertEqual(prompt[0], TOKENS.bos)
        self.assertEqual(prompt[1:], TOKENIZER.encode("Write a haiku.", add_special_tokens=False).ids)
        chat = {TOKENS.user_start, TOKENS.user_end, TOKENS.assistant_start, TOKENS.assistant_end}
        self.assertFalse(chat & set(prompt))
        result = generator.complete("Write a haiku.")
        self.assertEqual(result["prompt_tokens"], len(prompt))
        self.assertLessEqual(result["answer_tokens"], 6)

    def test_answers_end_at_every_stop_token(self):
        generator = ChatGenerator(tiny_model().eval(), TOKENIZER, max_new_tokens=50)
        for stop in generator.stop_ids:
            with patch.object(generator, "_generate_ids", return_value=[11, 12, stop, 13]):
                ids, info = generator.respond([TOKENS.bos], 50)
            self.assertEqual(ids, [11, 12])
            self.assertTrue(info["stopped"])


class BootstrapTest(unittest.TestCase):
    def test_identical_results_give_zero_with_a_zero_interval(self):
        rows = {k: {"key": k, "prompt_level_strict": k % 2 == 0, "inst_level_strict": [True, k % 3 == 0]}
                for k in range(40)}
        for result in compare_ifeval(rows, rows, samples=500, seed=1):
            self.assertEqual(result["difference"], 0.0)
            self.assertEqual(result["ci95"], [0.0, 0.0])

    def test_instruction_level_accuracy_counts_instructions_not_prompts(self):
        a = {1: {"prompt_level_strict": False, "inst_level_strict": [False, False, False]},
             2: {"prompt_level_strict": True, "inst_level_strict": [True]}}
        b = {1: {"prompt_level_strict": True, "inst_level_strict": [True, True, True]},
             2: {"prompt_level_strict": True, "inst_level_strict": [True]}}
        results = {r["metric"]: r for r in compare_ifeval(a, b, samples=200, seed=1)}
        self.assertAlmostEqual(results["inst_level_strict"]["a"], 1 / 4)
        self.assertAlmostEqual(results["inst_level_strict"]["difference"], 3 / 4)
        self.assertAlmostEqual(results["prompt_level_strict"]["difference"], 1 / 2)

    def test_loss_difference_is_token_weighted_and_pairing_is_enforced(self):
        a = {"x": {"loss_sum": 10.0, "tokens": 10}, "y": {"loss_sum": 2.0, "tokens": 1}}
        b = {"x": {"loss_sum": 9.0, "tokens": 10}, "y": {"loss_sum": 2.0, "tokens": 1}}
        (result,) = compare_loss(a, b, samples=200, seed=1)
        self.assertAlmostEqual(result["difference"], (11.0 - 12.0) / 11)
        with self.assertRaises(ValueError):
            compare_loss(a, {"x": b["x"]}, samples=200, seed=1)

    def test_interval_covers_a_known_shift(self):
        rng = np.random.default_rng(0)
        base = rng.random(300) < 0.3
        better = base | (rng.random(300) < 0.2)
        point, draws = ratio_bootstrap(base, np.ones(300), better, np.ones(300), samples=2000, seed=3)
        low, high = np.percentile(draws, [2.5, 97.5])
        self.assertGreater(low, 0.0)
        self.assertLess(low, point)
        self.assertLess(point, high)


@unittest.skipUnless(torch.cuda.is_available() and FLASH_ATTN_AVAILABLE, "needs CUDA and FlashAttention")
class CachedGenerationTest(unittest.TestCase):
    def test_early_stop_keeps_every_token_before_the_stop(self):
        from inference import KVGenerator
        model = tiny_model().to(device="cuda", dtype=torch.bfloat16).eval()
        generator = KVGenerator(model, 1, temperature=0.0)
        prompt = torch.tensor([ChatGenerator(model, TOKENIZER).chat_prompt(
            [{"role": "user", "content": "Count to three."}])], device="cuda")
        full = generator.generate(prompt, 96)[0].tolist()
        stop = full[40]  # pretend the 41st token ends the answer
        stopped = generator.generate(prompt, 96, stop_ids=(stop,), check_every=8)[0].tolist()
        first = full.index(stop)
        # Stops at the first check after the stop token: the next multiple of 8.
        self.assertEqual(len(stopped), 8 * (first // 8 + 1))
        self.assertEqual(stopped, full[:len(stopped)])


if __name__ == "__main__":
    unittest.main()
