"""Part C training: log-probabilities, the DPOP loss, a short CPU run, and the delta merge."""
from __future__ import annotations

from dataclasses import asdict
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tokenizers import Tokenizer

from model import MiniPLE, MiniPLEConfig
from sft import dpo
from sft.chat import ChatTokens, render_conversation
from sft.data import write_split
from sft.merge_deltas import main as merge_main, merge
from sft.prepare import sha256_file

TOKENIZER = Tokenizer.from_file(str(ROOT / "baselines/validation/tokenizer.json"))
TOKENS = ChatTokens.from_tokenizer(TOKENIZER)


def tiny_model(seed=0) -> MiniPLE:
    torch.manual_seed(seed)
    cfg = MiniPLEConfig(n_layers=2, d_model=64, d_ff=128, n_heads=2, n_kv_heads=1, head_dim=32,
                        local_window=16, attention_pattern="LG", max_seq_len=256,
                        attn_backend="sdpa", loss_backend="chunked")
    model = MiniPLE(cfg)
    with torch.no_grad():
        for block in model.blocks:
            block.attn.out_proj.weight.normal_(0, 0.02)
            block.mlp.fc2.weight.normal_(0, 0.02)
    return model


def pair_record(i: int) -> dict:
    n = i % 5 + 2
    words = " ".join(["green"] * n)
    return {"key": f"k{i}", "shape": "edit" if i % 4 else "symmetric", "kind": "lowercase",
            "constraints": [], "broken": None, "prompt": f"Say green {n} times.",
            "chosen": words, "rejected": words.upper(), "chosen_tokens": 0, "rejected_tokens": 0}


def write_pairs(directory: Path, n_train: int, n_dev: int) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name, count, offset in (("train", n_train, 0), ("dev", n_dev, 1000)):
        with (directory / f"{name}.jsonl").open("w") as handle:
            for i in range(count):
                handle.write(json.dumps(pair_record(i + offset)) + "\n")
    (directory / "manifest.json").write_text("{}\n")


class LogProbTest(unittest.TestCase):
    def setUp(self):
        self.model = tiny_model().eval()
        _, self.rows = dpo.load_pairs_from_records([pair_record(i) for i in range(6)], TOKENIZER, TOKENS)

    def test_sequence_logprob_is_the_sum_over_answer_tokens(self):
        flat = [side for pair in self.rows for side in pair]
        inputs, targets, mask = dpo.collate_rows(flat)
        with torch.no_grad():
            ours = dpo.sequence_logprobs(self.model, inputs, targets, mask)
            logits = self.model(inputs, return_logits=True)["logits"]
        expected = (F.log_softmax(logits.float(), -1).gather(-1, targets[..., None])[..., 0] * mask).sum(1)
        torch.testing.assert_close(ours, expected, rtol=1e-4, atol=1e-4)
        # with gradients (chunks recomputed in the backward pass) the value is the same
        again = dpo.sequence_logprobs(self.model, inputs, targets, mask)
        torch.testing.assert_close(again.detach(), ours, rtol=1e-5, atol=1e-5)
        again.sum().backward()
        self.assertIsNotNone(self.model.token_embedding.weight.grad)

    def test_padding_does_not_change_a_pair(self):
        with torch.no_grad():
            alone = dpo.pair_logprobs(self.model, self.rows, [3], torch.device("cpu"), torch.float32)
            together = dpo.pair_logprobs(self.model, self.rows, [0, 3, 5], torch.device("cpu"), torch.float32)
        torch.testing.assert_close(alone[0], together[0][1:2], rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(alone[1], together[1][1:2], rtol=1e-5, atol=1e-5)


class LossTest(unittest.TestCase):
    def test_at_the_reference_the_loss_is_log_two(self):
        lp = torch.tensor([-5.0, -9.0])
        loss, dc, dr, penalty = dpo.dpop_loss(lp, lp - 1, lp, lp - 1, beta=0.1, lam=50.0)
        torch.testing.assert_close(loss, torch.full((2,), math.log(2)))
        self.assertEqual(float(penalty.abs().sum()), 0.0)

    def test_without_lambda_it_is_dpo_and_the_penalty_acts_only_below_the_reference(self):
        pc, pr, rc, rr = torch.tensor([-4.0]), torch.tensor([-8.0]), torch.tensor([-5.0]), torch.tensor([-6.0])
        loss, *_ = dpo.dpop_loss(pc, pr, rc, rr, beta=0.1, lam=0.0)
        torch.testing.assert_close(loss, -F.logsigmoid(0.1 * ((pc - rc) - (pr - rr))))
        same, *_ = dpo.dpop_loss(pc, pr, rc, rr, beta=0.1, lam=50.0)  # chosen above reference: no penalty
        torch.testing.assert_close(same, loss)
        lower, *_ = dpo.dpop_loss(pc - 2, pr - 4, rc, rr, beta=0.1, lam=50.0)  # same gap, chosen below
        plain, *_ = dpo.dpop_loss(pc - 2, pr - 4, rc, rr, beta=0.1, lam=0.0)
        self.assertGreater(float(lower), float(plain))


class StepPlanTest(unittest.TestCase):
    def test_steps_hold_every_pair_once_and_fit_the_budget(self):
        _, rows = dpo.load_pairs_from_records([pair_record(i) for i in range(40)], TOKENIZER, TOKENS)
        steps = dpo.plan_steps(rows, pairs_per_step=8, micro_tokens=120, epochs=1, seed=3)
        self.assertEqual(len(steps), 5)
        seen = [i for step in steps for micro in step for i in micro]
        self.assertEqual(sorted(seen), list(range(40)))
        for step in steps:
            self.assertEqual(sum(len(m) for m in step), 8)
            for micro in step:
                self.assertLessEqual(2 * len(micro) * max(dpo.pair_length(rows[i]) for i in micro), 120)
        self.assertEqual(steps, dpo.plan_steps(rows, 8, 120, 1, 3))


class RunTest(unittest.TestCase):
    def test_short_run_learns_the_pairs_and_writes_a_loadable_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            write_pairs(tmp / "pairs", n_train=96, n_dev=16)
            sft_data = tmp / "sft"
            sft_data.mkdir()
            rows = [render_conversation([{"role": "user", "content": "Say hi."},
                                         {"role": "assistant", "content": "hi " * (i % 3 + 1)}], TOKENIZER, TOKENS)
                    for i in range(6)]
            write_split(sft_data, "dev", rows)
            init = tiny_model()
            torch.save({"model": init.state_dict(), "model_config": asdict(init.cfg), "step": 7,
                        "sft": {"base_checkpoint_sha256": "b" * 64}}, tmp / "init.pt")
            out = tmp / "run"
            dpo.main(["--pairs-dir", str(tmp / "pairs"), "--init", str(tmp / "init.pt"), "--init-sha256", "any",
                      "--sft-data-dir", str(sft_data), "--out-dir", str(out), "--device", "cpu",
                      "--dtype", "fp32", "--pairs-per-step", "16", "--micro-tokens", "256",
                      "--lr", "2e-3", "--muon-lr", "2e-3", "--eval-every", "3", "--log-every", "1",
                      "--epochs", "2", "--tokenizer-dir", str(ROOT / "baselines/validation")])

            summary = json.loads((out / "summary.json").read_text())
            start, end = summary["start_dev_pairs"], summary["final_dev_pairs"]
            self.assertAlmostEqual(start["margin"], 0.0, places=4)  # policy starts at the reference
            self.assertGreater(end["accuracy"], start["accuracy"])
            self.assertLess(end["loss"], start["loss"])
            self.assertIn("symmetric", end["by_shape"])
            self.assertIsNotNone(summary["sft_dev_loss"]["end"])

            state = torch.load(out / "final.pt", map_location="cpu", weights_only=False)
            reloaded = MiniPLE(MiniPLEConfig.from_checkpoint(state["model_config"]))
            reloaded.load_state_dict(state["model"], strict=True)
            self.assertEqual(state["sft"]["base_checkpoint_sha256"], "b" * 64)
            self.assertEqual(state["dpo"]["init_checkpoint_sha256"], sha256_file(tmp / "init.pt"))
            self.assertEqual(state["dpo"]["steps"], 12)

            with self.assertRaises(SystemExit):  # a used run directory is never reused
                dpo.main(["--pairs-dir", str(tmp / "pairs"), "--init", str(tmp / "init.pt"),
                          "--out-dir", str(out)])


class MergeTest(unittest.TestCase):
    def test_merge_scales_the_sft_change_and_keeps_the_preference_change(self):
        base = {"w": torch.tensor([1.0, 2.0]), "n": torch.tensor([3])}
        sft = {"w": torch.tensor([3.0, 6.0]), "n": torch.tensor([3])}
        tuned = {"w": torch.tensor([3.5, 5.0]), "n": torch.tensor([3])}
        torch.testing.assert_close(merge(base, sft, tuned, 1.0)["w"], tuned["w"])
        torch.testing.assert_close(merge(base, sft, tuned, 0.0)["w"], torch.tensor([1.5, 1.0]))
        torch.testing.assert_close(merge(base, sft, tuned, 0.5)["w"], torch.tensor([2.5, 3.0]))

    def test_lineage_is_checked(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            model = tiny_model()
            state = {"model": model.state_dict(), "model_config": asdict(model.cfg), "step": 0}
            torch.save(state, tmp / "base.pt")
            torch.save({**state, "sft": {"base_checkpoint_sha256": sha256_file(tmp / "base.pt")}}, tmp / "sft.pt")
            torch.save({**state, "sft": {}, "dpo": {"init_checkpoint_sha256": sha256_file(tmp / "sft.pt")}},
                       tmp / "tuned.pt")
            merge_main(["--base", str(tmp / "base.pt"), "--sft", str(tmp / "sft.pt"),
                        "--tuned", str(tmp / "tuned.pt"), "--a", "0.5", "--out", str(tmp / "m.pt")])
            merged = torch.load(tmp / "m.pt", map_location="cpu", weights_only=False)
            self.assertEqual(merged["merge"]["a"], 0.5)
            with self.assertRaises(SystemExit):  # tuned did not start from base.pt
                merge_main(["--base", str(tmp / "base.pt"), "--sft", str(tmp / "base.pt"),
                            "--tuned", str(tmp / "tuned.pt"), "--a", "0.5", "--out", str(tmp / "x.pt")])


if __name__ == "__main__":
    unittest.main()
