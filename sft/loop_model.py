"""MiniPLE with a looped middle block, retrofitted during SFT.

The 18 layers are split into a prelude (layers 0-4), a recurrent block
(layers 5-12) and a coda (layers 13-17). The first pass through the block is
the original model. Every extra pass r = 2, 3, ... updates the state through a
learned per-channel gate:

    e   = prelude(x)
    s_1 = block(e)
    s_i = s_(i-1) + g * (block(s_(i-1) + e) - s_(i-1))      for i >= 2
    out = coda(s_r)

g = gain * gate, and the gate starts at zero, so at step 0 the looped model
returns exactly the 50B model's outputs for every r. Each block layer reuses
its own per-layer embedding (PLE) on every pass. The gate adds d_model = 640
parameters; nothing else is new.

The gain only scales the gate's effective learning rate: with AdamW each step
moves the gate by roughly the learning rate, so without it the gate could not
open within a few hundred SFT steps.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from model import MiniPLE, MiniPLEConfig


@dataclass
class LoopConfig:
    first: int = 5          # first layer of the recurrent block
    last: int = 12          # last layer of the recurrent block, inclusive
    gain: float = 10.0
    max_recurrence: int = 4

    def validate(self, n_layers: int) -> None:
        if not 0 < self.first <= self.last < n_layers - 1:
            raise ValueError("The recurrent block needs at least one prelude and one coda layer")
        if self.gain <= 0 or self.max_recurrence < 1:
            raise ValueError("gain must be positive and max_recurrence at least 1")


class LoopedMiniPLE(MiniPLE):
    """MiniPLE whose middle layers can run several times per token."""

    def __init__(self, cfg: MiniPLEConfig, loop: LoopConfig):
        super().__init__(cfg)
        loop.validate(cfg.n_layers)
        self.loop = loop
        # Registered after every MiniPLE module, so the shared weights are
        # initialised exactly as in the plain model.
        self.loop_gate = nn.Parameter(torch.zeros(cfg.d_model))
        self.recurrence = 1

    @property
    def block_size(self) -> int:
        return self.loop.last - self.loop.first + 1

    @property
    def cache_slots(self) -> int:
        """KV caches needed at the current recurrence: one per layer application."""
        return self.cfg.n_layers + (self.recurrence - 1) * self.block_size

    def _run_layer(self, index, x, layer_ples, mask, kv_cache, cache_lengths, slot):
        block = self.blocks[index]
        if self.cfg.gradient_checkpointing and self.training:
            return checkpoint(block, x, layer_ples[index], mask, use_reentrant=False)
        cache = kv_cache[slot] if kv_cache is not None else None
        return block(x, layer_ples[index], mask, cache, cache_lengths)

    def _decoder(self, input_ids: torch.Tensor, kv_cache=None, cache_lengths=None) -> torch.Tensor:
        _, t = input_ids.shape
        if t > self.cfg.max_seq_len:
            raise ValueError(f"sequence length {t} exceeds max_seq_len={self.cfg.max_seq_len}")
        if not 1 <= self.recurrence <= self.loop.max_recurrence:
            raise ValueError(f"recurrence must be in 1..{self.loop.max_recurrence}")

        token_emb = self._cast_embedding_activation(self.token_embedding(input_ids))
        x = token_emb * math.sqrt(self.cfg.d_model)
        layer_ples = self._build_ple(input_ids, token_emb).unbind(dim=2)
        mask = self.local_mask[:t, :t]
        first, last = self.loop.first, self.loop.last
        slot = 0

        def run(layers, state):
            nonlocal slot
            for index in layers:
                state = self._run_layer(index, state, layer_ples, mask, kv_cache, cache_lengths, slot)
                slot += 1
            return state

        prelude = run(range(first), x)
        state = run(range(first, last + 1), prelude)
        gate = (self.loop.gain * self.loop_gate).to(state.dtype)
        for _ in range(self.recurrence - 1):
            state = state + gate * (run(range(first, last + 1), state + prelude) - state)
        state = run(range(last + 1, self.cfg.n_layers), state)

        hidden = self.final_norm(state).to(state.dtype)
        if cache_lengths is not None:
            cache_lengths.add_(t)
        return hidden


def build_model(state: dict, *, attn: str = "auto", grad_checkpointing: bool = False,
                recurrence: int | None = None) -> MiniPLE:
    """Rebuild a plain or looped model from a checkpoint dictionary.

    A plain checkpoint loads strictly into MiniPLE. A looped one stores its
    LoopConfig under "loop", and its state dict has exactly one extra key,
    loop_gate. recurrence sets the passes used at evaluation (default 1).
    """
    cfg = MiniPLEConfig.from_checkpoint(state["model_config"])
    cfg.attn_backend = attn
    cfg.gradient_checkpointing = grad_checkpointing
    if "loop" not in state:
        if recurrence not in (None, 1):
            raise ValueError("A plain checkpoint has no loop; recurrence must be 1")
        model = MiniPLE(cfg)
        model.load_state_dict(state["model"], strict=True)
        return model
    model = LoopedMiniPLE(cfg, LoopConfig(**state["loop"]))
    model.load_state_dict(state["model"], strict=True)
    model.recurrence = recurrence or 1
    return model


def loop_from_plain(model: MiniPLE, loop: LoopConfig) -> LoopedMiniPLE:
    """Wrap pretrained plain weights in a looped model with the gate closed."""
    looped = LoopedMiniPLE(model.cfg, loop)
    missing, unexpected = looped.load_state_dict(model.state_dict(), strict=False)
    if unexpected or missing != ["loop_gate"]:
        raise ValueError(f"Unexpected keys when adding the loop: missing={missing}, unexpected={unexpected}")
    return looped


def loop_metadata(model: MiniPLE) -> dict | None:
    return asdict(model.loop) if isinstance(model, LoopedMiniPLE) else None


class RecurrenceSchedule:
    """How many passes each optimizer step uses during training.

    With sampling "uniform", r is drawn uniformly from 1..cap, where cap grows
    linearly from 1 to max_recurrence over the first ramp_frac of the steps.
    With "fixed", every step uses max_recurrence. r is drawn from a generator
    seeded by (seed, step), separate from everything else: the data order is the
    same as in the plain control, and a resumed run draws the same r again.
    """

    def __init__(self, max_recurrence: int, total_steps: int, ramp_frac: float,
                 sampling: str, seed: int):
        if sampling not in ("uniform", "fixed"):
            raise ValueError("sampling must be 'uniform' or 'fixed'")
        self.max_recurrence = max_recurrence
        self.ramp_steps = round(ramp_frac * total_steps)
        self.sampling = sampling
        self.seed = seed

    def cap(self, step: int) -> int:
        if self.ramp_steps == 0 or step >= self.ramp_steps:
            return self.max_recurrence
        return 1 + int((self.max_recurrence - 1) * step / self.ramp_steps)

    def __call__(self, step: int) -> int:
        if self.sampling == "fixed":
            return self.max_recurrence
        generator = torch.Generator().manual_seed(self.seed * 1_000_003 + step)
        return int(torch.randint(1, self.cap(step) + 1, (1,), generator=generator))
