"""Figures of the report, made from the files in runs/.

    python report/figures.py            # needs matplotlib; writes report/figures/

ifeval_copies: correct IFEval dev answers, split into answers that repeat the prompt and answers
that do not. An answer repeats the prompt when it contains at least half of the prompt's 8-word
sequences. This split was defined after seeing the scores. Underlying data: *.json next to the plots.
"""
from __future__ import annotations

import json
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report/figures"
MODELS = [("Base (50B)", "e0_base"), ("Interpolated, a=0.25", "interp_e0_sft_s1337_a0.25"),
          ("Control", "e0_sft_s1337"), ("+ constraints", "e2_constraints_s1337"),
          ("+ varied wording", "e3_constraints_s1337"), ("Smol-SmolTalk", "e4_smol_smoltalk_s1337")]
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
BLUE, ORANGE = "#2a78d6", "#eb6834"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Nimbus Roman", "DejaVu Serif"],
                     "font.size": 8, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": INK, "pdf.fonttype": 42})


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def ngrams(text: str, n: int = 8) -> set[tuple[str, ...]]:
    words = re.findall(r"\w+", text.lower())
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


def repeats_prompt(sample: dict) -> bool:
    prompt = ngrams(sample["prompt"])
    return bool(prompt) and len(prompt & ngrams(sample["response"])) >= len(prompt) / 2


def clean(axis) -> None:
    for side in ("top", "right", "left"):
        axis.spines[side].set_visible(False)
    axis.spines["bottom"].set_color("#c2c2c2")
    axis.tick_params(length=0)


def ifeval_copies() -> None:
    rows = []
    for label, run in MODELS:
        samples = read(ROOT / f"runs/{run}/ifeval_dev_samples.jsonl")
        correct = [s for s in samples if s["prompt_level_strict"]]
        copied = sum(map(repeats_prompt, correct))
        rows.append({"model": label, "run": run, "prompts": len(samples), "correct": len(correct),
                     "correct_repeating_prompt": copied, "correct_not_repeating": len(correct) - copied})
    (OUT / "ifeval_copies.json").write_text(json.dumps(rows, indent=2) + "\n")
    figure, axis = plt.subplots(figsize=(3.25, 1.55))
    for y, row in enumerate(rows):
        own, copied = row["correct_not_repeating"], row["correct_repeating_prompt"]
        axis.barh(y, own, height=0.62, color=BLUE, edgecolor="white", label="own answer" if y == 0 else None)
        axis.barh(y, copied, left=own, height=0.62, color=ORANGE, edgecolor="white",
                  label="repeats the prompt" if y == 0 else None)
        axis.text(own + copied + 0.8, y, f"{own} + {copied}", va="center", fontsize=7.5)
    axis.set_yticks(range(len(rows)), [row["model"] for row in rows])
    axis.invert_yaxis()
    axis.set_xlim(0, 70)
    axis.set_xlabel("correct answers out of 270 (IFEval dev, strict)", labelpad=2)
    axis.grid(axis="x", color=GRID, linewidth=0.6)
    axis.set_axisbelow(True)
    clean(axis)
    axis.legend(loc="lower right", frameon=False, fontsize=7.5, handlelength=1, borderaxespad=0)
    figure.savefig(OUT / "ifeval_copies.pdf", bbox_inches="tight", pad_inches=0.02)
    figure.savefig(OUT / "ifeval_copies.png", dpi=200, bbox_inches="tight", pad_inches=0.02)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    ifeval_copies()
