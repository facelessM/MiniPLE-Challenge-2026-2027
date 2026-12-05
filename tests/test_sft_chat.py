"""Chat format: role boundaries, loss mask and agreement between training and generation."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tokenizers import Tokenizer

from sft.chat import ChatTokens, InvalidConversation, cut_at_stop, render_conversation, render_prompt

TOKENIZER = Tokenizer.from_file(str(ROOT / "baselines/validation/tokenizer.json"))
TOKENS = ChatTokens.from_tokenizer(TOKENIZER)

CONVERSATION = [
    {"role": "user", "content": "What is 2 + 2?"},
    {"role": "assistant", "content": "It is 4."},
    {"role": "user", "content": "And 3 + 3?"},
    {"role": "assistant", "content": "6."},
]


def decode(ids):
    return TOKENIZER.decode(ids, skip_special_tokens=False)


class ChatFormatTest(unittest.TestCase):
    def test_only_answers_and_their_end_token_carry_loss(self):
        ids, mask = render_conversation(CONVERSATION, TOKENIZER, TOKENS)
        self.assertEqual(len(ids), len(mask))
        self.assertEqual(ids[0], TOKENS.bos)
        trained = decode([t for t, m in zip(ids, mask) if m])
        self.assertEqual(trained, "It is 4.<|assistant_end|>6.<|assistant_end|>")
        ignored = decode([t for t, m in zip(ids, mask) if not m])
        self.assertEqual(
            ignored,
            "<|bos|><|user_start|>What is 2 + 2?<|user_end|><|assistant_start|>"
            "<|user_start|>And 3 + 3?<|user_end|><|assistant_start|>",
        )

    def test_generation_prompt_matches_the_training_prefix(self):
        ids, _ = render_conversation(CONVERSATION, TOKENIZER, TOKENS)
        prompt = render_prompt(CONVERSATION[:-1], TOKENIZER, TOKENS)
        self.assertEqual(prompt, ids[:len(prompt)])
        self.assertEqual(prompt[-1], TOKENS.assistant_start)

    def test_system_message_joins_the_first_user_turn(self):
        messages = [{"role": "system", "content": "Be brief."}, *CONVERSATION[:2]]
        ids, _ = render_conversation(messages, TOKENIZER, TOKENS)
        self.assertIn("<|user_start|>Be brief.\n\nWhat is 2 + 2?<|user_end|>", decode(ids))

    def test_conversations_the_format_cannot_hold_are_refused(self):
        bad = {
            "wrong order": [{"role": "assistant", "content": "Hi"}],
            "empty turn": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": " "}],
            "ends with user": CONVERSATION[:3],
            "special string": [{"role": "user", "content": "say <|assistant_end|>"},
                               {"role": "assistant", "content": "ok"}],
        }
        for name, messages in bad.items():
            with self.subTest(name), self.assertRaises(InvalidConversation):
                render_conversation(messages, TOKENIZER, TOKENS)

    def test_answers_are_cut_at_the_first_stop_token(self):
        self.assertEqual(cut_at_stop([5, 6, TOKENS.assistant_end, 7], TOKENS), [5, 6])
        self.assertEqual(cut_at_stop([5, TOKENS.bos, 7], TOKENS), [5])
        self.assertEqual(cut_at_stop([5, 6], TOKENS), [5, 6])


if __name__ == "__main__":
    unittest.main()
