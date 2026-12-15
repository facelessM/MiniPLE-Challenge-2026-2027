"""Aggregate the blind human-evaluation sheets (experiments/PROPOSAL.md, Part A).

    python experiments/score_human_eval.py runs/human_eval/scorer_1.xlsx runs/human_eval/scorer_2.xlsx \\
        --key runs/human_eval/key.json --out runs/human_eval/summary.json

Computes per-model means, exact agreement and Cohen's kappa, overall and by category.
Needs openpyxl.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random

from openpyxl import load_workbook

CRITERIA = ("follows", "correct", "readable")
LABELS = (0, 1, 2)


def read_sheet(path: Path, expected_codes: set[str]) -> dict[str, dict[str, int]]:
    book = load_workbook(path, data_only=True)
    sheet = book.active
    scores: dict[str, dict[str, int]] = {}
    errors: list[str] = []
    for row_idx, row in enumerate(sheet.iter_rows(min_row=2, values_only=True), start=2):
        code = row[0]
        if code is None:
            continue
        code = str(code).strip()
        if code in scores:
            errors.append(f"{path.name} row {row_idx}: duplicate code {code}")
            continue
        vals: dict[str, int] = {}
        for col_offset, name in enumerate(CRITERIA):
            raw = row[4 + col_offset] if len(row) > 4 + col_offset else None
            if raw is None or str(raw).strip() == "":
                errors.append(f"{path.name} row {row_idx} ({code}): missing '{name}'")
                continue
            try:
                fval = float(str(raw).strip())
                if not fval.is_integer():
                    raise ValueError
                val = int(fval)
            except ValueError:
                errors.append(f"{path.name} row {row_idx} ({code}): invalid '{name}'={raw!r}")
                continue
            if val not in LABELS:
                errors.append(f"{path.name} row {row_idx} ({code}): out-of-range '{name}'={val}")
                continue
            vals[name] = val
        if len(vals) == len(CRITERIA):
            scores[code] = vals

    missing = sorted(expected_codes - scores.keys())
    extra = sorted(scores.keys() - expected_codes)
    if missing:
        errors.append(f"{path.name}: missing codes {missing[:10]}{'...' if len(missing) > 10 else ''}")
    if extra:
        errors.append(f"{path.name}: unexpected codes {extra[:10]}{'...' if len(extra) > 10 else ''}")
    if errors:
        raise SystemExit("Invalid scoring sheet:\n  " + "\n  ".join(errors))
    return scores


def exact_agreement(a: list[int], b: list[int]) -> float:
    return sum(x == y for x, y in zip(a, b)) / len(a)


def cohen_kappa(a: list[int], b: list[int]) -> float | None:
    n = len(a)
    po = exact_agreement(a, b)
    pe = sum((a.count(k) / n) * (b.count(k) / n) for k in LABELS)
    if pe >= 1.0:
        return None
    return (po - pe) / (1.0 - pe)


def paired_bootstrap_ci(diffs: list[float], n_boot: int = 10000, seed: int = 1337) -> tuple[float, float]:
    rng = random.Random(seed)
    n = len(diffs)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return means[int(0.025 * n_boot)], means[int(0.975 * n_boot)]


def summarize_subset(codes: list[str], key: dict, s1: dict, s2: dict, models: list[str]) -> dict:
    agreement: dict[str, dict] = {}
    for crit in CRITERIA:
        a = [s1[c][crit] for c in codes]
        b = [s2[c][crit] for c in codes]
        agreement[crit] = {
            "exact": round(exact_agreement(a, b), 4),
            "kappa": None if (k := cohen_kappa(a, b)) is None else round(k, 4),
        }
    all_a = [s1[c][crit] for c in codes for crit in CRITERIA]
    all_b = [s2[c][crit] for c in codes for crit in CRITERIA]
    agreement["overall"] = {
        "exact": round(exact_agreement(all_a, all_b), 4),
        "kappa": None if (k := cohen_kappa(all_a, all_b)) is None else round(k, 4),
    }

    by_model: dict[str, dict] = {}
    for model in models:
        m_codes = [c for c in codes if key[c]["model"] == model]
        stats: dict[str, float] = {}
        for crit in CRITERIA:
            vals = [(s1[c][crit] + s2[c][crit]) / 2.0 for c in m_codes]
            stats[crit] = round(sum(vals) / len(vals), 4)
        stats["mean"] = round(sum(stats[crit] for crit in CRITERIA) / len(CRITERIA), 4)
        stats["n_prompts"] = len(m_codes)
        by_model[model] = stats

    paired = {}
    if len(models) == 2:
        m0, m1 = models
        code_map = {(key[c]["model"], key[c]["id"]): c for c in codes}
        prompt_ids = sorted({key[c]["id"] for c in codes})
        for crit in CRITERIA:
            diffs = [
                (s1[code_map[(m1, pid)]][crit] + s2[code_map[(m1, pid)]][crit]) / 2.0
                - (s1[code_map[(m0, pid)]][crit] + s2[code_map[(m0, pid)]][crit]) / 2.0
                for pid in prompt_ids
            ]
            lo, hi = paired_bootstrap_ci(diffs)
            paired[crit] = {
                "diff": round(sum(diffs) / len(diffs), 4),
                "ci95": [round(lo, 4), round(hi, 4)],
            }
        mean_diffs = [
            sum(
                (s1[code_map[(m1, pid)]][crit] + s2[code_map[(m1, pid)]][crit]) / 2.0
                - (s1[code_map[(m0, pid)]][crit] + s2[code_map[(m0, pid)]][crit]) / 2.0
                for crit in CRITERIA
            ) / len(CRITERIA)
            for pid in prompt_ids
        ]
        lo, hi = paired_bootstrap_ci(mean_diffs)
        paired["mean"] = {
            "diff": round(sum(mean_diffs) / len(mean_diffs), 4),
            "ci95": [round(lo, 4), round(hi, 4)],
        }

    return {"n_items": len(codes), "models": by_model, "paired_diff": paired, "agreement": agreement}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sheets", type=Path, nargs=2, help="Completed scorer_1.xlsx and scorer_2.xlsx")
    parser.add_argument("--key", type=Path, default=Path("runs/human_eval/key.json"))
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON output path")
    args = parser.parse_args()

    key = json.loads(args.key.read_text(encoding="utf-8"))
    expected = set(key.keys())
    s1 = read_sheet(args.sheets[0], expected)
    s2 = read_sheet(args.sheets[1], expected)

    models = sorted({v["model"] for v in key.values()})
    categories = sorted({v["category"] for v in key.values()})
    all_codes = sorted(expected)

    summary = {
        "sheets": [str(p) for p in args.sheets],
        "key": str(args.key),
        "models": models,
        "overall": summarize_subset(all_codes, key, s1, s2, models),
        "by_category": {
            cat: summarize_subset([c for c in all_codes if key[c]["category"] == cat], key, s1, s2, models)
            for cat in categories
        },
    }

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    ov = summary["overall"]
    print(f"Models: {models} ({ov['n_items']} rated answers)")
    print("\nOverall means (0-2, average of 2 scorers):")
    for m in models:
        st = ov["models"][m]
        print(f"  {m:16s} follows={st['follows']:.3f}  correct={st['correct']:.3f}  "
              f"readable={st['readable']:.3f}  mean={st['mean']:.3f}")
    if ov["paired_diff"]:
        print(f"\nPaired diff ({models[1]} - {models[0]}), 95% bootstrap CI:")
        for k, v in ov["paired_diff"].items():
            print(f"  {k:10s} {v['diff']:+.3f}  [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]")
    print("\nInter-rater agreement (overall):")
    for k, v in ov["agreement"].items():
        kap = "n/a" if v["kappa"] is None else f"{v['kappa']:.3f}"
        print(f"  {k:10s} exact={v['exact'] * 100:5.1f}%  kappa={kap}")

    print("\nBy category (mean 0-2 | overall exact / kappa):")
    for cat in categories:
        c = summary["by_category"][cat]
        m_str = "  ".join(f"{m}={c['models'][m]['mean']:.2f}" for m in models)
        ag = c["agreement"]["overall"]
        kap = "n/a" if ag["kappa"] is None else f"{ag['kappa']:.3f}"
        print(f"  {cat:14s} {m_str}  | exact={ag['exact'] * 100:5.1f}%  kappa={kap}")


if __name__ == "__main__":
    main()
