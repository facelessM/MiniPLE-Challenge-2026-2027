"""Figures of the report, made from the files in runs/.

    python report/figures.py            # needs matplotlib; writes report/figures/

ifeval_copies: correct IFEval dev answers, split into answers that repeat the prompt and answers
that do not. An answer repeats the prompt when it contains at least half of the prompt's 8-word
sequences. This split was defined after seeing the scores.
ifeval_copies_test: the same split on the test half, for every model scored there. The counts are
recomputed from runs/final_test/ when those files are present, otherwise read from
figures/ifeval_copies_test.json (copied from the final_test rows of experiments/LEDGER.md).
curves: dev loss during training, with and without the loop, and the mean gate of the looped runs.
Underlying data: *.json next to the plots.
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
                     "ytick.color": INK, "pdf.fonttype": 42, "mathtext.fontset": "stix"})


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


TEST_MODELS = [("Base (50B)", "e0_base"), ("Interpolated, a=0.25", "interp_e0_sft_s1337_a0.25"),
               ("Pairs, merged, a=0.25", "merge_e6_dpop_lr3x_s1337_a0.25"), ("Control", "e0_sft_s1337"),
               ("+ constraints", "e2_constraints_s1337"), ("Smol-SmolTalk", "e4_smol_smoltalk_s1337"),
               ("+ varied wording", "e3_constraints_s1337"), ("Pairs (DPO-Positive)", "e6_dpop_lr3x_s1337")]


def ifeval_copies_test() -> None:
    files = [ROOT / f"runs/final_test/{run}/ifeval_test_samples.jsonl" for _, run in TEST_MODELS]
    if all(f.exists() for f in files):
        rows = []
        for (label, run), path in zip(TEST_MODELS, files):
            correct = [s for s in read(path) if s["prompt_level_strict"]]
            copied = sum(map(repeats_prompt, correct))
            rows.append({"model": label, "run": run, "correct": len(correct),
                         "correct_repeating_prompt": copied, "correct_not_repeating": len(correct) - copied})
        (OUT / "ifeval_copies_test.json").write_text(json.dumps(rows, indent=2) + "\n")
    else:
        rows = json.loads((OUT / "ifeval_copies_test.json").read_text())
    figure, axis = plt.subplots(figsize=(3.25, 1.75))
    for y, row in enumerate(rows):
        own, copied = row["correct_not_repeating"], row["correct_repeating_prompt"]
        axis.barh(y, own, height=0.62, color=BLUE, edgecolor="white", label="own answer" if y == 0 else None)
        axis.barh(y, copied, left=own, height=0.62, color=ORANGE, edgecolor="white",
                  label="repeats the prompt" if y == 0 else None)
        axis.text(own + copied + 0.8, y, f"{own} + {copied}", va="center", fontsize=7.5)
    axis.set_yticks(range(len(rows)), [row["model"] for row in rows])
    axis.invert_yaxis()
    axis.set_xlim(0, 70)
    axis.set_xlabel("correct answers out of 271 (IFEval test, strict)", labelpad=2)
    axis.grid(axis="x", color=GRID, linewidth=0.6)
    axis.set_axisbelow(True)
    clean(axis)
    axis.legend(loc="center right", frameon=False, fontsize=7.5, handlelength=1, borderaxespad=0)
    figure.savefig(OUT / "ifeval_copies_test.pdf", bbox_inches="tight", pad_inches=0.02)
    figure.savefig(OUT / "ifeval_copies_test.png", dpi=200, bbox_inches="tight", pad_inches=0.02)


def curves() -> None:
    pairs = [("SmolTalk, $k$=10", "e0_sft_s1337", "e1_loop_s1337", BLUE),
             ("Smol-SmolTalk, $k$=100", "e4_smol_smoltalk_s1337", "e5_loop_smol_s1337", ORANGE)]
    figure, (loss, gate) = plt.subplots(1, 2, figsize=(3.25, 1.45), gridspec_kw={"wspace": 0.42})
    data = {}
    for label, plain, looped, color in pairs:
        dev = {run: [e for e in read(ROOT / f"runs/{run}/metrics.jsonl") if e["event"] == "dev"]
               for run in (plain, looped)}
        data[plain] = [[e["step"], e["dev_loss"]] for e in dev[plain]]
        data[looped] = [[e["step"], e["dev_loss_by_r"]["2"], e["gate_mean_abs"]]
                        for e in dev[looped] if "dev_loss_by_r" in e]
        loss.plot(*zip(*data[plain]), color=color, linewidth=1.3)
        loss.plot([r[0] for r in data[looped]], [r[1] for r in data[looped]], linestyle="none", marker="o",
                  markersize=3.4, color=color, markeredgecolor="white", markeredgewidth=0.5)
        gate.plot([0] + [r[0] for r in data[looped]], [0] + [r[2] for r in data[looped]], color=color, linewidth=1.3,
                  label=label)
    (OUT / "curves.json").write_text(json.dumps(
        {"columns": {"plain": ["step", "dev loss"], "looped": ["step", "dev loss at r=2", "mean |g|"]}, **data},
        indent=1) + "\n")
    gate.axhline(0.01, color=MUTED, linewidth=0.8, linestyle=(0, (3, 2)))
    loss.plot([], [], color=MUTED, linewidth=1.3, label="plain")
    loss.plot([], [], color=MUTED, linestyle="none", marker="o", markersize=3.4, label="looped, $r$=2")
    loss.legend(loc="upper right", frameon=False, fontsize=7, handlelength=1.2, borderaxespad=0)
    for axis, title in ((loss, "dev loss"), (gate, "mean $|g|$")):
        axis.set_title(title, fontsize=8, loc="left", color=INK, pad=4)
        axis.set_xlabel("training step", labelpad=2)
        axis.set_xticks([0, 500, 1000])
        axis.grid(axis="y", color=GRID, linewidth=0.6)
        axis.set_axisbelow(True)
        axis.tick_params(axis="y", labelcolor=MUTED, pad=2)
        clean(axis)
    gate.set_ylim(0, 0.024)
    figure.legend(*gate.get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False, fontsize=7.5,
                  handlelength=1.2, bbox_to_anchor=(0.5, -0.28))
    figure.savefig(OUT / "curves.pdf", bbox_inches="tight", pad_inches=0.02)
    figure.savefig(OUT / "curves.png", dpi=200, bbox_inches="tight", pad_inches=0.02)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    curves()
    ifeval_copies()
    ifeval_copies_test()
