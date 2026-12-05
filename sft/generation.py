"""Greedy chat generation for a MiniPLE checkpoint.

On CUDA this uses the course's cached FlashAttention generator. Elsewhere it
falls back to recomputing the full prefix at every step, which is slow but
gives the same tokens and lets the tests run on a CPU.
"""
from __future__ import annotations

from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from attention_sinks import FLASH_ATTN_AVAILABLE
from model import MiniPLE, MiniPLEConfig
from sft.chat import ChatTokens, cut_at_stop, render_prompt


def load_for_generation(checkpoint: Path, device: torch.device) -> MiniPLE:
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = MiniPLEConfig.from_checkpoint(state["model_config"])
    use_flash = device.type == "cuda" and FLASH_ATTN_AVAILABLE
    cfg.attn_backend = "flash" if use_flash else "sdpa"
    cfg.gradient_checkpointing = False
    model = MiniPLE(cfg)
    model.load_state_dict(state["model"], strict=True)
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    return model.to(device=device, dtype=dtype).eval()


class ChatGenerator:
    """Answer one conversation at a time with greedy decoding."""

    def __init__(self, model: MiniPLE, tokenizer, max_new_tokens: int = 1024):
        self.model = model
        self.tokenizer = tokenizer
        self.tokens = ChatTokens.from_tokenizer(tokenizer)
        self.max_new_tokens = max_new_tokens
        self.cached = None
        weight = model.token_embedding.weight
        if weight.is_cuda and FLASH_ATTN_AVAILABLE:
            from inference import KVGenerator
            self.cached = KVGenerator(model, 1, temperature=0.0)

    @torch.inference_mode()
    def _generate_ids(self, prompt: list[int], max_new_tokens: int) -> list[int]:
        device = self.model.token_embedding.weight.device
        inputs = torch.tensor([prompt], dtype=torch.long, device=device)
        if self.cached is not None:
            return self.cached.generate(inputs, max_new_tokens)[0].tolist()
        generated = []
        for _ in range(max_new_tokens):
            logits = self.model(inputs, return_logits=True)["logits"][0, -1]
            token = int(logits.argmax())
            generated.append(token)
            if token in (self.tokens.assistant_end, self.tokens.bos):
                break
            inputs = torch.cat([inputs, inputs.new_tensor([[token]])], dim=1)
        return generated

    def answer(self, messages: list[dict], max_new_tokens: int | None = None) -> dict:
        """Generate the next assistant turn; reports whether it ended by itself."""
        prompt = render_prompt(messages, self.tokenizer, self.tokens)
        budget = min(max_new_tokens or self.max_new_tokens, self.model.cfg.max_seq_len - len(prompt))
        if budget < 1:
            raise ValueError("The prompt leaves no room for an answer in the context window")
        generated = self._generate_ids(prompt, budget)
        kept = cut_at_stop(generated, self.tokens)
        return {
            "text": self.tokenizer.decode(kept, skip_special_tokens=False),
            "prompt_tokens": len(prompt),
            "answer_tokens": len(kept),
            "stopped": len(kept) < len(generated),
        }
