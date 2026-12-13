"""Greedy chat generation for a MiniPLE checkpoint.

On CUDA this uses the course's cached FlashAttention generator, which stops
once the answer has ended (checked every 32 tokens). Elsewhere, or with
use_cache=False, it recomputes the full prefix at every step: slow, but the
reference that sft.check_generation compares the cached path against, and
what the CPU tests run.
"""
from __future__ import annotations

from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from attention_sinks import FLASH_ATTN_AVAILABLE
from model import MiniPLE
from sft.loop_model import build_model
from sft.chat import ChatTokens, cut_at_stop, render_prompt


def load_for_generation(checkpoint: Path, device: torch.device,
                        recurrence: int | None = None) -> MiniPLE:
    """Plain or looped model; recurrence sets the passes of a looped one."""
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    use_flash = device.type == "cuda" and FLASH_ATTN_AVAILABLE
    model = build_model(state, attn="flash" if use_flash else "sdpa", recurrence=recurrence)
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    return model.to(device=device, dtype=dtype).eval()


class ChatGenerator:
    """Answer one conversation at a time with greedy decoding."""

    def __init__(self, model: MiniPLE, tokenizer, max_new_tokens: int = 1024,
                 use_cache: bool = True):
        self.model = model
        self.tokenizer = tokenizer
        self.tokens = ChatTokens.from_tokenizer(tokenizer)
        # The tokens cut_at_stop ends an answer at.
        self.stop_ids = (self.tokens.assistant_end, self.tokens.bos, self.tokens.user_start)
        self.max_new_tokens = max_new_tokens
        self.cached = None
        weight = model.token_embedding.weight
        if use_cache and weight.is_cuda and FLASH_ATTN_AVAILABLE:
            from inference import KVGenerator
            self.cached = KVGenerator(model, 1, temperature=0.0)

    @torch.inference_mode()
    def _generate_ids(self, prompt: list[int], max_new_tokens: int) -> list[int]:
        device = self.model.token_embedding.weight.device
        inputs = torch.tensor([prompt], dtype=torch.long, device=device)
        if self.cached is not None:
            return self.cached.generate(inputs, max_new_tokens, stop_ids=self.stop_ids)[0].tolist()
        generated = []
        for _ in range(max_new_tokens):
            logits = self.model(inputs, return_logits=True)["logits"][0, -1]
            token = int(logits.argmax())
            generated.append(token)
            if token in self.stop_ids:
                break
            inputs = torch.cat([inputs, inputs.new_tensor([[token]])], dim=1)
        return generated

    def respond(self, prompt: list[int], max_new_tokens: int | None = None) -> tuple[list[int], dict]:
        """Answer token ids (stop token excluded) and the summary answer() returns."""
        budget = min(max_new_tokens or self.max_new_tokens, self.model.cfg.max_seq_len - len(prompt))
        if budget < 1:
            raise ValueError("The prompt leaves no room for an answer in the context window")
        generated = self._generate_ids(prompt, budget)
        kept = cut_at_stop(generated, self.tokens)
        return kept, {
            "text": self.tokenizer.decode(kept, skip_special_tokens=False),
            "prompt_tokens": len(prompt),
            "answer_tokens": len(kept),
            "stopped": len(kept) < len(generated),
        }

    def chat_prompt(self, messages: list[dict]) -> list[int]:
        return render_prompt(messages, self.tokenizer, self.tokens)

    def raw_prompt(self, text: str) -> list[int]:
        """<|bos|> and the plain text: the input format the base model was pretrained on."""
        return [self.tokens.bos, *self.tokenizer.encode(text, add_special_tokens=False).ids]

    def answer(self, messages: list[dict], max_new_tokens: int | None = None) -> dict:
        """Generate the next assistant turn; reports whether it ended by itself."""
        return self.respond(self.chat_prompt(messages), max_new_tokens)[1]

    def complete(self, text: str, max_new_tokens: int | None = None) -> dict:
        """Continue plain text without the chat format, for the untuned base model.

        It ends at the same stop tokens as answer(); a base model usually ends
        a document with <|bos|> or runs to the token limit.
        """
        return self.respond(self.raw_prompt(text), max_new_tokens)[1]
