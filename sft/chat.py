"""Chat format shared by training, generation and evaluation.

A conversation becomes one token row:

    <|bos|> <|user_start|> question <|user_end|>
            <|assistant_start|> answer <|assistant_end|> ...

Only the assistant's words and its <|assistant_end|> carry loss: the model
should learn what to answer and when to stop, not how to write the user's
turn. The tokenizer has no system role, so a system message is prepended to
the first user turn, as nanochat does.
"""
from __future__ import annotations

from dataclasses import dataclass

from tokenizers import Tokenizer

SPECIAL_TOKENS = (
    "<|bos|>",
    "<|user_start|>",
    "<|user_end|>",
    "<|assistant_start|>",
    "<|assistant_end|>",
    "<|python_start|>",
    "<|python_end|>",
    "<|output_start|>",
    "<|output_end|>",
)


class InvalidConversation(ValueError):
    """Raised for conversations the chat format cannot represent."""


@dataclass(frozen=True)
class ChatTokens:
    bos: int
    user_start: int
    user_end: int
    assistant_start: int
    assistant_end: int

    @classmethod
    def from_tokenizer(cls, tokenizer: Tokenizer) -> "ChatTokens":
        ids = {}
        for name in ("bos", "user_start", "user_end", "assistant_start", "assistant_end"):
            token_id = tokenizer.token_to_id(f"<|{name}|>")
            if token_id is None:
                raise ValueError(f"Tokenizer has no <|{name}|> token")
            ids[name] = token_id
        return cls(**ids)


def normalize_messages(messages: list[dict], *, ends_with: str = "assistant") -> list[dict]:
    """Return alternating user/assistant turns, or raise InvalidConversation.

    The text itself is kept as it is. A conversation is refused when a turn is
    empty, the roles do not alternate, or the text contains one of the
    tokenizer's special strings: those would be encoded as real role tokens
    and silently move the loss mask.
    """
    turns = [{"role": m["role"], "content": m["content"]} for m in messages]
    if turns and turns[0]["role"] == "system":
        system = turns.pop(0)["content"]
        if not turns or turns[0]["role"] != "user":
            raise InvalidConversation("system message is not followed by a user turn")
        turns[0]["content"] = f"{system}\n\n{turns[0]['content']}"

    if not turns:
        raise InvalidConversation("no turns")
    for index, turn in enumerate(turns):
        expected = "user" if index % 2 == 0 else "assistant"
        if turn["role"] != expected:
            raise InvalidConversation(f"turn {index} is {turn['role']!r}, expected {expected!r}")
        if not isinstance(turn["content"], str) or not turn["content"].strip():
            raise InvalidConversation(f"turn {index} is empty")
        if any(special in turn["content"] for special in SPECIAL_TOKENS):
            raise InvalidConversation(f"turn {index} contains a special token string")
    if turns[-1]["role"] != ends_with:
        raise InvalidConversation(f"last turn must be from the {ends_with}")
    return turns


def render_conversation(
    messages: list[dict], tokenizer: Tokenizer, tokens: ChatTokens
) -> tuple[list[int], list[int]]:
    """Token ids and a 0/1 loss mask of the same length for one conversation."""
    ids, mask = [tokens.bos], [0]
    for turn in normalize_messages(messages, ends_with="assistant"):
        content = tokenizer.encode(turn["content"], add_special_tokens=False).ids
        if turn["role"] == "user":
            part = [tokens.user_start, *content, tokens.user_end]
            ids += part
            mask += [0] * len(part)
        else:
            ids.append(tokens.assistant_start)
            mask.append(0)
            ids += [*content, tokens.assistant_end]
            mask += [1] * (len(content) + 1)
    return ids, mask


def render_prompt(messages: list[dict], tokenizer: Tokenizer, tokens: ChatTokens) -> list[int]:
    """Token ids that end with <|assistant_start|>, ready for generation."""
    ids = [tokens.bos]
    for turn in normalize_messages(messages, ends_with="user"):
        content = tokenizer.encode(turn["content"], add_special_tokens=False).ids
        if turn["role"] == "user":
            ids += [tokens.user_start, *content, tokens.user_end]
        else:
            ids += [tokens.assistant_start, *content, tokens.assistant_end]
    ids.append(tokens.assistant_start)
    return ids


def cut_at_stop(generated: list[int], tokens: ChatTokens) -> list[int]:
    """Keep the generated answer up to the first end-of-turn or document token."""
    for index, token in enumerate(generated):
        if token in (tokens.assistant_end, tokens.bos, tokens.user_start):
            return generated[:index]
    return generated
