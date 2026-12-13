"""SFT training on a tiny CPU model: loss definition, padding, accumulation, a full run."""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tokenizers import Tokenizer

from model import MiniPLE, MiniPLEConfig
from sft.chat import ChatTokens, render_conversation
from sft.data import ConversationSplit, collate, write_split
from sft.generation import ChatGenerator
from sft import train as sft_train
from sft.train import assistant_loss, main as train_main

TOKENIZER = Tokenizer.from_file(str(ROOT / "baselines/validation/tokenizer.json"))
TOKENS = ChatTokens.from_tokenizer(TOKENIZER)


def tiny_model(seed=0) -> MiniPLE:
    torch.manual_seed(seed)
    cfg = MiniPLEConfig(n_layers=2, d_model=64, d_ff=128, n_heads=2, n_kv_heads=1, head_dim=32,
                        local_window=16, attention_pattern="LG", max_seq_len=256,
                        attn_backend="sdpa", loss_backend="chunked")
    model = MiniPLE(cfg)
    # The zero-initialised output projections would make every block an identity;
    # give them small values so the tests exercise attention and the MLP.
    with torch.no_grad():
        for block in model.blocks:
            block.attn.out_proj.weight.normal_(0, 0.02)
            block.mlp.fc2.weight.normal_(0, 0.02)
    return model


def conversations(n):
    rows = []
    for i in range(n):
        messages = [{"role": "user", "content": f"Count to {i % 7 + 1}, please."},
                    {"role": "assistant", "content": " ".join(str(k) for k in range(1, i % 7 + 2))}]
        rows.append(render_conversation(messages, TOKENIZER, TOKENS))
    return rows


class LossTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        write_split(Path(self.tmp.name), "train", conversations(6))
        self.split = ConversationSplit(Path(self.tmp.name), "train")
        self.model = tiny_model().eval()

    def tearDown(self):
        self.tmp.cleanup()

    def test_loss_equals_cross_entropy_over_masked_positions(self):
        inputs, targets, mask = collate(self.split, [0, 3, 5])
        with torch.no_grad():
            loss = assistant_loss(self.model, inputs, targets, mask)
            logits = self.model(inputs, return_logits=True)["logits"]
        expected = F.cross_entropy(logits[mask], targets[mask])
        torch.testing.assert_close(loss, expected, rtol=1e-5, atol=1e-5)

    def test_padding_does_not_change_a_conversation_loss(self):
        with torch.no_grad():
            parts = []
            for i in (2, 5):
                inputs, targets, mask = collate(self.split, [i])
                parts.append((assistant_loss(self.model, inputs, targets, mask), int(mask.sum())))
            inputs, targets, mask = collate(self.split, [2, 5])
            together = assistant_loss(self.model, inputs, targets, mask)
        weighted = sum(loss * n for loss, n in parts) / sum(n for _, n in parts)
        torch.testing.assert_close(together, weighted, rtol=1e-5, atol=1e-5)

    def test_token_weighted_accumulation_matches_one_large_batch(self):
        model = tiny_model().train()

        def gradients(groups):
            model.zero_grad(set_to_none=True)
            batches = [collate(self.split, g) for g in groups]
            total = sum(int(m.sum()) for _, _, m in batches)
            for inputs, targets, mask in batches:
                loss = assistant_loss(model, inputs, targets, mask)
                (loss * (int(mask.sum()) / total)).backward()
            return [p.grad.clone() for p in model.parameters()]

        whole = gradients([[0, 1, 2, 3, 4, 5]])
        split = gradients([[0, 1], [2, 3, 4], [5]])
        for a, b in zip(whole, split):
            torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-6)


class TrainingRunTest(unittest.TestCase):
    def test_short_run_writes_a_checkpoint_the_course_tools_can_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            data = tmp / "data"
            data.mkdir()
            write_split(data, "train", conversations(60))
            write_split(data, "dev", conversations(4))
            base = tiny_model()
            torch.save({"model": base.state_dict(), "model_config": asdict(base.cfg), "step": 0},
                       tmp / "base.pt")
            out = tmp / "run"
            train_main(["--data-dir", str(data), "--out-dir", str(out),
                        "--base-checkpoint", str(tmp / "base.pt"), "--base-sha256", "any",
                        "--device", "cpu", "--dtype", "fp32", "--micro-tokens", "64",
                        "--accum", "2", "--lr", "1e-3", "--muon-lr", "1e-3",
                        "--eval-every", "2", "--log-every", "1", "--max-steps", "4"])

            events = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]
            dev = [e for e in events if e["event"] == "dev"]
            self.assertEqual([e["step"] for e in dev], [0, 2, 4])
            self.assertLess(dev[-1]["dev_loss"], dev[0]["dev_loss"])
            train = [e for e in events if e["event"] == "train"]
            self.assertEqual(train[-1]["step"], 4)
            self.assertLess(train[-1]["assistant_tokens"], train[-1]["input_tokens"])

            state = torch.load(out / "final.pt", map_location="cpu", weights_only=False)
            cfg = MiniPLEConfig.from_checkpoint(state["model_config"])
            reloaded = MiniPLE(cfg)
            reloaded.load_state_dict(state["model"], strict=True)
            self.assertEqual(state["step"], 4)
            self.assertTrue((out / "summary.json").exists())

            # PROTOCOL.md, Timing and hardware: what every run must record
            env = json.loads((out / "run.json").read_text())["environment"]
            for key in ("torch", "cuda", "flash_attn", "liger_kernel", "dtype", "compile",
                        "torch_threads", "omp_num_threads"):
                self.assertIn(key, env)
            for record in (train[-1], json.loads((out / "summary.json").read_text())):
                self.assertIn("peak_allocated_gib", record)
                self.assertIn("peak_reserved_gib", record)

            with self.assertRaises(SystemExit):  # a used run directory is never reused
                train_main(["--data-dir", str(data), "--out-dir", str(out),
                            "--base-checkpoint", str(tmp / "base.pt"), "--base-sha256", "any"])


class ResumeTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        write_split(self.root, "train", conversations(60))
        write_split(self.root, "dev", conversations(4))
        base = tiny_model()
        torch.save({"model": base.state_dict(), "model_config": asdict(base.cfg), "step": 0},
                   self.root / "base.pt")

    def tearDown(self):
        self.tmp.cleanup()

    def train(self, name, *extra):
        train_main(["--data-dir", str(self.root), "--out-dir", str(self.root / name),
                    "--base-checkpoint", str(self.root / "base.pt"), "--base-sha256", "any",
                    "--device", "cpu", "--dtype", "fp32", "--micro-tokens", "64", "--accum", "2",
                    "--lr", "1e-3", "--muon-lr", "1e-3", "--eval-every", "2", "--log-every", "1",
                    "--max-steps", "6", "--save-every", "2", *extra])

    def interrupt(self, name, at_step):
        """Kill the run right after the training record of at_step is written."""
        real_log = sft_train.log

        def log_then_die(out_dir, event, **values):
            real_log(out_dir, event, **values)
            if event == "train" and values["step"] == at_step:
                raise KeyboardInterrupt

        with mock.patch.object(sft_train, "log", log_then_die), self.assertRaises(KeyboardInterrupt):
            self.train(name, "--resume")

    def test_interrupted_run_ends_with_the_same_weights(self):
        self.train("whole")
        self.interrupt("broken", at_step=3)  # saved at 2, so step 3 is repeated
        self.train("broken", "--resume")

        whole, broken = (torch.load(self.root / name / "final.pt", weights_only=False)
                         for name in ("whole", "broken"))
        for key, value in whole["model"].items():
            self.assertTrue(torch.equal(value, broken["model"][key]), key)
        self.assertEqual(whole["sft"]["tokens_seen"], broken["sft"]["tokens_seen"])
        self.assertEqual(whole["sft"]["final_dev_loss"], broken["sft"]["final_dev_loss"])

        summary = json.loads((self.root / "broken/summary.json").read_text())
        self.assertEqual([(r["from_step"], r["replayed_steps"]) for r in summary["resumes"]], [(2, 1)])
        self.assertFalse((self.root / "broken/latest.pt").exists())

        # The same command on a finished run is a no-op, so a restarted job moves on to evaluation.
        before = (self.root / "broken/metrics.jsonl").read_text()
        self.train("broken", "--resume")
        self.assertEqual(before, (self.root / "broken/metrics.jsonl").read_text())

    def test_changed_settings_or_missing_state_are_refused(self):
        self.interrupt("changed", at_step=3)
        with self.assertRaisesRegex(SystemExit, "lr"):
            self.train("changed", "--resume", "--lr", "2e-3")
        self.interrupt("unsaved", at_step=1)
        with self.assertRaisesRegex(SystemExit, "no latest.pt"):
            self.train("unsaved", "--resume")


class GenerationTest(unittest.TestCase):
    def test_answer_respects_the_budget_and_reports_how_it_ended(self):
        generator = ChatGenerator(tiny_model().eval(), TOKENIZER, max_new_tokens=8)
        result = generator.answer([{"role": "user", "content": "Hello"}])
        self.assertLessEqual(result["answer_tokens"], 8)
        self.assertEqual(set(result), {"text", "prompt_tokens", "answer_tokens", "stopped"})


if __name__ == "__main__":
    unittest.main()
