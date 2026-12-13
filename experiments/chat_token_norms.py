"""Embedding norms of the special chat tokens against ordinary tokens (plan 1B).

    python experiments/chat_token_norms.py --checkpoint baselines/50b/final_l3_mix.pt \
        --out runs/checks/chat_token_norms_50b.json

Pretraining never shows the chat tokens as input, so their rows may be close to
untrained. token_embedding is also the output matrix, so there its rows still
receive a gradient from the softmax; ple_embedding is input only. The numbers
inform the choice between keeping and re-initialising these rows.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sft.train import sha256_file
from tokenizer_utils import load_fixed_nanochat_tokenizer

INIT_STD = 0.02  # MiniPLE._init_weights


def describe(weight: torch.Tensor, special: dict[str, int]) -> dict:
    weight = weight.float()
    norms = weight.norm(dim=1)
    ordinary = torch.ones(len(weight), dtype=torch.bool)
    ordinary[list(special.values())] = False
    reference = norms[ordinary]
    centre = weight[ordinary].mean(dim=0)
    unit = torch.nn.functional.normalize(weight[list(special.values())], dim=1)
    return {
        "norm_of_an_untrained_row": INIT_STD * math.sqrt(weight.shape[1]),
        "ordinary_norm_quantiles": {str(q): float(torch.quantile(reference, q))
                                    for q in (0.0, 0.01, 0.5, 0.99, 1.0)},
        "special": {name: {"norm": float(norms[i]),
                           "fraction_of_ordinary_below": float((reference < norms[i]).float().mean()),
                           "cosine_with_mean_row": float(torch.cosine_similarity(weight[i], centre, dim=0))}
                    for name, i in special.items()},
        "special_pairwise_cosine": [[round(v, 3) for v in row] for row in (unit @ unit.T).tolist()],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tokenizer-dir", type=Path, default=Path("baselines/validation"))
    args = parser.parse_args()

    tokenizer, _ = load_fixed_nanochat_tokenizer(args.tokenizer_dir)
    special = {token.content: i for i, token in sorted(tokenizer.get_added_tokens_decoder().items())}
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)["model"]
    report = {"checkpoint": str(args.checkpoint), "checkpoint_sha256": sha256_file(args.checkpoint),
              "special_token_ids": special,
              **{name: describe(state[f"{name}.weight"], special)
                 for name in ("token_embedding", "ple_embedding")}}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
