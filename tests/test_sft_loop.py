"""Looped SFT model: starts as the base model, stays causal, trains its gate, reloads."""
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

from model import MiniPLE, MiniPLEConfig
from sft.data import write_split
from sft.loop_model import LoopConfig, LoopedMiniPLE, RecurrenceSchedule, build_model, loop_from_plain
from sft.train import main as train_main
from tests.test_sft_train import conversations


def tiny_plain(seed=0) -> MiniPLE:
    torch.manual_seed(seed)
    cfg = MiniPLEConfig(n_layers=6, d_model=64, d_ff=128, n_heads=2, n_kv_heads=1, head_dim=32,
                        local_window=16, attention_pattern="GLLGLG", max_seq_len=128,
                        attn_backend="sdpa", loss_backend="chunked")
    model = MiniPLE(cfg)
    with torch.no_grad():  # non-zero output projections, so every block does something
        for block in model.blocks:
            block.attn.out_proj.weight.normal_(0, 0.02)
            block.mlp.fc2.weight.normal_(0, 0.02)
    return model.eval()


LOOP = LoopConfig(first=2, last=3, gain=10.0, max_recurrence=4)
TOKENS = torch.randint(0, 32_768, (2, 24), generator=torch.Generator().manual_seed(1))


def logits(model, tokens=TOKENS):
    with torch.no_grad():
        return model(tokens, return_logits=True)["logits"]


class LoopedModelTest(unittest.TestCase):
    def test_closed_gate_reproduces_the_base_model_at_every_r(self):
        plain = tiny_plain()
        looped = loop_from_plain(plain, LOOP).eval()
        for r in range(1, 5):
            looped.recurrence = r
            torch.testing.assert_close(logits(looped), logits(plain), rtol=0, atol=0)

    def test_only_the_gate_is_new(self):
        plain = tiny_plain()
        looped = loop_from_plain(plain, LOOP)
        n_plain = sum(p.numel() for p in plain.parameters())
        self.assertEqual(sum(p.numel() for p in looped.parameters()), n_plain + plain.cfg.d_model)
        self.assertEqual(looped.cache_slots, plain.cfg.n_layers)
        looped.recurrence = 3
        self.assertEqual(looped.cache_slots, plain.cfg.n_layers + 2 * 2)

    def test_open_gate_changes_outputs_only_when_looping(self):
        looped = loop_from_plain(tiny_plain(), LOOP).eval()
        with torch.no_grad():
            looped.loop_gate.normal_(0, 0.05)
        looped.recurrence = 1
        torch.testing.assert_close(logits(looped), logits(tiny_plain()), rtol=0, atol=0)
        looped.recurrence = 2
        self.assertGreater(float((logits(looped) - logits(tiny_plain())).abs().max()), 1e-4)

    def test_closed_gate_still_receives_a_gradient(self):
        looped = loop_from_plain(tiny_plain(), LOOP).train()
        looped.recurrence = 2
        loss = looped(TOKENS[:, :-1], TOKENS[:, 1:])
        loss.backward()
        self.assertGreater(float(looped.loop_gate.grad.abs().sum()), 0)

    def test_looped_model_is_causal(self):
        looped = loop_from_plain(tiny_plain(), LOOP).eval()
        with torch.no_grad():
            looped.loop_gate.normal_(0, 0.05)
        looped.recurrence = 3
        changed = TOKENS.clone()
        changed[:, 12:] = (changed[:, 12:] + 7) % 32_768
        torch.testing.assert_close(logits(looped)[:, :12], logits(looped, changed)[:, :12])

    def test_checkpoint_round_trip(self):
        looped = loop_from_plain(tiny_plain(), LOOP).eval()
        with torch.no_grad():
            looped.loop_gate.normal_(0, 0.05)
        looped.recurrence = 2
        state = {"model": looped.state_dict(), "model_config": asdict(looped.cfg),
                 "loop": asdict(looped.loop), "step": 1}
        rebuilt = build_model(state, attn="sdpa", recurrence=2).eval()
        self.assertIsInstance(rebuilt, LoopedMiniPLE)
        torch.testing.assert_close(logits(rebuilt), logits(looped), rtol=0, atol=0)
        plain_state = {"model": tiny_plain().state_dict(), "model_config": asdict(looped.cfg), "step": 1}
        self.assertNotIsInstance(build_model(plain_state, attn="sdpa"), LoopedMiniPLE)
        with self.assertRaises(ValueError):
            build_model(plain_state, attn="sdpa", recurrence=2)


class ScheduleTest(unittest.TestCase):
    def test_uniform_cap_ramps_and_draws_are_reproducible(self):
        schedule = RecurrenceSchedule(4, total_steps=100, ramp_frac=0.2, sampling="uniform", seed=1)
        self.assertEqual(schedule.cap(0), 1)
        self.assertEqual(schedule.cap(20), 4)
        draws = [schedule(step) for step in range(100)]
        self.assertTrue(all(1 <= r <= schedule.cap(s) for s, r in enumerate(draws)))
        self.assertEqual(draws, [schedule(step) for step in range(100)])
        self.assertEqual(set(draws[20:]), {1, 2, 3, 4})

    def test_fixed_always_uses_the_maximum(self):
        schedule = RecurrenceSchedule(2, total_steps=10, ramp_frac=0.5, sampling="fixed", seed=1)
        self.assertEqual({schedule(s) for s in range(10)}, {2})


class LoopedTrainingRunTest(unittest.TestCase):
    def test_short_looped_run_opens_the_gate_and_reloads(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            data = tmp / "data"
            data.mkdir()
            write_split(data, "train", conversations(60))
            write_split(data, "dev", conversations(4))
            base = tiny_plain()
            cfg = asdict(base.cfg)
            torch.save({"model": base.state_dict(), "model_config": cfg, "step": 0}, tmp / "base.pt")
            out = tmp / "run"
            train_main(["--data-dir", str(data), "--out-dir", str(out),
                        "--base-checkpoint", str(tmp / "base.pt"), "--base-sha256", "any",
                        "--device", "cpu", "--dtype", "fp32", "--micro-tokens", "64",
                        "--accum", "2", "--lr", "1e-3", "--muon-lr", "1e-3",
                        "--eval-every", "2", "--log-every", "1", "--max-steps", "4",
                        "--loop-r", "2", "--loop-sampling", "fixed", "--loop-eval-r", "1,2",
                        "--loop-layers", "2-3"])

            events = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]
            train = [e for e in events if e["event"] == "train"]
            dev = [e for e in events if e["event"] == "dev"]
            self.assertEqual({e["recurrence"] for e in train}, {2})
            self.assertGreater(train[-1]["gate_mean_abs"], 0)
            self.assertEqual(set(dev[-1]["dev_loss_by_r"]), {"1", "2"})
            run = json.loads((out / "run.json").read_text())
            self.assertEqual(run["parameters"]["total"], sum(p.numel() for p in base.parameters()) + 64)

            state = torch.load(out / "final.pt", map_location="cpu", weights_only=False)
            self.assertEqual(state["loop"]["max_recurrence"], 2)
            model = build_model(state, attn="sdpa", recurrence=2)
            self.assertIsInstance(model, LoopedMiniPLE)


if __name__ == "__main__":
    unittest.main()
