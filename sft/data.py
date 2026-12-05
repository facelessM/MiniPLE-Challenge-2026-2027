"""Tokenized conversations on disk and the batches the trainer reads.

Each split is stored as three files:

    <split>_tokens.bin    uint16 token ids of all conversations, back to back
    <split>_mask.bin      uint8 loss mask aligned with the tokens
    <split>_offsets.npy   int64 start of every conversation, plus the end

Conversations are never packed together. A batch holds whole conversations
padded on the right, so attention never crosses from one conversation into
another and padding never changes the earlier positions of a causal model.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


def write_split(out_dir: Path, split: str, rows: list[tuple[list[int], list[int]]]) -> None:
    lengths = np.array([len(ids) for ids, _ in rows], dtype=np.int64)
    offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    tokens = np.fromiter((t for ids, _ in rows for t in ids), dtype=np.uint16, count=int(offsets[-1]))
    mask = np.fromiter((v for _, row_mask in rows for v in row_mask), dtype=np.uint8,
                       count=int(offsets[-1]))
    tokens.tofile(out_dir / f"{split}_tokens.bin")
    mask.tofile(out_dir / f"{split}_mask.bin")
    np.save(out_dir / f"{split}_offsets.npy", offsets)


class ConversationSplit:
    """Read-only view of one prepared split."""

    def __init__(self, data_dir: Path, split: str):
        self.tokens = np.memmap(data_dir / f"{split}_tokens.bin", dtype=np.uint16, mode="r")
        self.mask = np.memmap(data_dir / f"{split}_mask.bin", dtype=np.uint8, mode="r")
        self.offsets = np.load(data_dir / f"{split}_offsets.npy")
        if self.offsets[-1] != len(self.tokens) or len(self.tokens) != len(self.mask):
            raise ValueError(f"{split}: token, mask and offset files do not agree")
        self.lengths = np.diff(self.offsets)

    def __len__(self) -> int:
        return len(self.lengths)

    def __getitem__(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        start, end = self.offsets[index], self.offsets[index + 1]
        return self.tokens[start:end], self.mask[start:end]


def make_batches(lengths: np.ndarray, max_tokens: int, seed: int) -> list[list[int]]:
    """Group conversations of similar length into batches of at most max_tokens.

    The budget counts padded positions (rows x longest row). Shuffling first and
    sorting only inside windows of a few hundred conversations keeps batches
    tight without ordering the whole epoch from short to long.
    """
    if lengths.max(initial=0) - 1 > max_tokens:
        raise ValueError("A conversation is longer than the batch token budget")
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(lengths))
    window = 512
    batches = []
    for start in range(0, len(order), window):
        chunk = sorted(order[start:start + window], key=lambda i: lengths[i])
        batch, longest = [], 0
        for index in chunk:
            row = int(lengths[index]) - 1  # inputs drop the last token
            if batch and max(longest, row) * (len(batch) + 1) > max_tokens:
                batches.append(batch)
                batch, longest = [], 0
            batch.append(int(index))
            longest = max(longest, row)
        if batch:
            batches.append(batch)
    rng.shuffle(batches)
    return batches


def collate(split: ConversationSplit, indices: list[int], pad_id: int = 0):
    """Inputs, next-token targets and loss mask for one batch, all [B, T].

    Position t predicts token t + 1, so the mask is shifted the same way as
    the targets. Padding positions get mask 0 and never reach the loss, so the
    pad id itself does not matter.
    """
    rows = [split[i] for i in indices]
    width = max(len(ids) for ids, _ in rows) - 1
    inputs = torch.full((len(rows), width), pad_id, dtype=torch.long)
    targets = torch.full((len(rows), width), pad_id, dtype=torch.long)
    loss_mask = torch.zeros((len(rows), width), dtype=torch.bool)
    for row, (ids, mask) in enumerate(rows):
        n = len(ids) - 1
        ids = torch.from_numpy(ids.astype(np.int64))
        inputs[row, :n] = ids[:-1]
        targets[row, :n] = ids[1:]
        loss_mask[row, :n] = torch.from_numpy(mask[1:].astype(bool))
    return inputs, targets, loss_mask
