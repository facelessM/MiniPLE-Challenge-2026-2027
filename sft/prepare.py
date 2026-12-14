"""Build an SFT dataset from a recipe: filter, deduplicate, split, tokenize.

    python -m sft.prepare --recipe sft/recipes/e0_smoltalk.json

Every decision is deterministic and recorded in manifest.json:

* invalid conversations (bad role order, empty turns, special-token strings)
  are dropped and counted by reason;
* exact duplicates are dropped across all subsets;
* any conversation whose user turns share a 13-word sequence with an IFEval
  prompt is dropped, because IFEval (its dev and test halves) is our
  instruction-following evaluation;
* a recipe can also reject conversations that contain our multiple-choice
  benchmark questions or the dev/test conversations of another dataset
  (sft/leakage.py);
* train, dev and test are split by a hash of the conversation, before
  tokenization, so the same conversation can never appear in two splits: dev
  takes the first dev_fraction of the hash range, test the next test_fraction
  (0 when the recipe has none), train the rest;
* conversations longer than the context are dropped, never truncated, so no
  answer loses its end-of-turn token.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sft.chat import ChatTokens, InvalidConversation, normalize_messages, render_conversation
from sft.data import write_split
from sft.leakage import build_filter
from tokenizer_utils import load_fixed_nanochat_tokenizer

WORD = re.compile(r"[a-z0-9]+")


def conversation_key(turns: list[dict]) -> str:
    """Hash of the conversation text, ignoring case and spacing."""
    text = "\n".join(f"{t['role']}: {' '.join(t['content'].lower().split())}" for t in turns)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def word_ngrams(text: str, n: int) -> set[tuple[str, ...]]:
    words = WORD.findall(text.lower())
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


def split_of(key: str, recipe: dict) -> str:
    position = int(key[:8], 16) / 2**32
    if position < recipe["dev_fraction"]:
        return "dev"
    if position < recipe["dev_fraction"] + recipe.get("test_fraction", 0.0):
        return "test"
    return "train"


def sample_rank(key: str, seed: int) -> str:
    return hashlib.sha256(f"{seed}:{key}".encode()).hexdigest()


def select_conversations(subsets, recipe, tokenizer, leak_prompts, leak_filter=None):
    """Apply the recipe to raw rows.

    subsets maps a subset name to an iterable of raw message lists, in the
    recipe's order. Returns (splits, index_rows, stats), where splits maps
    "train", "dev" and "test" to lists of (ids, mask). leak_filter, if given,
    returns a reason to reject a conversation or None.
    """
    tokens = ChatTokens.from_tokenizer(tokenizer)
    n = recipe["leak_check"]["ngram_words"]
    leak_ngrams = set().union(*(word_ngrams(p, n) for p in leak_prompts))
    seen = set()
    splits = {"train": [], "dev": [], "test": []}
    index, stats = [], {}

    for name, rows in subsets.items():
        wanted = recipe["subsets"][name]
        counts = Counter()
        candidates = []
        for messages in rows:
            counts["read"] += 1
            try:
                turns = normalize_messages(messages, ends_with="assistant")
            except InvalidConversation as error:
                counts["invalid: " + re.sub(r"^turn \d+ ", "", str(error))] += 1
                continue
            except (KeyError, TypeError):
                counts["invalid: malformed message"] += 1
                continue
            user_text = " ".join(t["content"] for t in turns if t["role"] == "user")
            if word_ngrams(user_text, n) & leak_ngrams:
                counts["overlaps IFEval"] += 1
                continue
            key = conversation_key(turns)
            candidates.append((sample_rank(key, recipe["seed"]), key, turns))

        kept = 0
        for _, key, turns in sorted(candidates, key=lambda c: c[:2]):
            if kept == wanted:
                break
            if key in seen:
                counts["duplicate"] += 1
                continue
            seen.add(key)
            reason = leak_filter(turns) if leak_filter else None
            if reason is not None:
                counts[reason] += 1
                continue
            ids, mask = render_conversation(turns, tokenizer, tokens)
            if len(ids) > recipe["max_tokens"]:
                counts["longer than context"] += 1
                continue
            split = split_of(key, recipe)
            splits[split].append((ids, mask))
            index.append({"split": split, "subset": name, "key": key,
                          "tokens": len(ids), "assistant_tokens": int(sum(mask))})
            counts[f"kept {split}"] += 1
            kept += 1
        counts["requested"] = wanted
        stats[name] = dict(counts)
    return splits, index, stats


def split_summary(rows) -> dict:
    return {
        "conversations": len(rows),
        "tokens": sum(len(ids) for ids, _ in rows),
        "assistant_tokens": sum(sum(mask) for _, mask in rows),
    }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_revision(repo: str, revision: str | None) -> str:
    from huggingface_hub import HfApi
    return HfApi().dataset_info(repo, revision=revision).sha


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, help="Default: data/sft/<recipe name>")
    parser.add_argument("--tokenizer-dir", type=Path, default=Path("baselines/validation"))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    from datasets import load_dataset

    recipe = json.loads(args.recipe.read_text())
    out_dir = args.out_dir or Path("data/sft") / recipe["name"]
    if out_dir.exists() and any(out_dir.iterdir()) and not args.overwrite:
        parser.error(f"{out_dir} is not empty; use --overwrite to rebuild it")
    out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer, tokenizer_path = load_fixed_nanochat_tokenizer(args.tokenizer_dir)

    revision = resolve_revision(recipe["dataset"], recipe["revision"])
    leak = recipe["leak_check"]
    leak_revision = resolve_revision(leak["dataset"], leak["revision"])
    for label, pinned, resolved in (("dataset", recipe["revision"], revision),
                                    ("leak-check dataset", leak["revision"], leak_revision)):
        if pinned is None:
            print(f"Recipe does not pin the {label} revision; using {resolved}. Pin it for later runs.")

    started = time.time()
    leak_prompts = load_dataset(leak["dataset"], split="train", revision=leak_revision)["prompt"]
    if "subset_column" in recipe:  # one table with a column that names the subset
        table = load_dataset(recipe["dataset"], split="train", revision=revision)
        rows_of = {name: [] for name in recipe["subsets"]}
        for i, name in enumerate(table[recipe["subset_column"]]):
            if name in rows_of:
                rows_of[name].append(i)
        subsets = {name: (row["messages"] for row in table.select(rows)) for name, rows in rows_of.items()}
    else:
        subsets = {
            name: (row["messages"] for row in load_dataset(recipe["dataset"], name, split="train",
                                                            revision=revision))
            for name in recipe["subsets"]
        }
    splits, index, stats = select_conversations(subsets, recipe, tokenizer, leak_prompts,
                                                build_filter(recipe, tokenizer))
    names = ["train", "dev"] + (["test"] if recipe.get("test_fraction", 0.0) > 0 else [])
    empty = [name for name in names if not splits[name]]
    if empty:
        raise SystemExit(f"Recipe produced an empty split: {', '.join(empty)}")

    for name in names:
        write_split(out_dir, name, splits[name])
    with (out_dir / "index.jsonl").open("w") as handle:
        for row in index:
            handle.write(json.dumps(row) + "\n")

    files = sorted(p for p in out_dir.iterdir() if p.name != "manifest.json")
    manifest = {
        "recipe": recipe,
        "dataset_revision": revision,
        "leak_check_revision": leak_revision,
        "leak_check_prompts": len(leak_prompts),
        "tokenizer_sha256": sha256_file(tokenizer_path),
        "per_subset": stats,
        **{name: split_summary(splits[name]) for name in names},
        "files": {p.name: sha256_file(p) for p in files},
        "seconds": round(time.time() - started, 1),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: manifest[k] for k in ["per_subset", *names]}, indent=2))


if __name__ == "__main__":
    main()
