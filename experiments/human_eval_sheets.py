"""Blind scoring sheets for the human evaluation (experiments/PROPOSAL.md, Part A).

    python experiments/human_eval_sheets.py runs/human_eval/e0_base.jsonl runs/human_eval/e0_sft_s1337.jsonl --out-dir runs/human_eval

Writes scorer_1.xlsx and scorer_2.xlsx, with the same answers in two different random
orders and no model name, and key.json, which maps each row code to its model. Scorers
must not open key.json. Needs openpyxl.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

RUBRIC = [("Follows the request", "0 = ignores or copies it, 1 = partly, 2 = fully"),
          ("Correct", "0 = wrong or meaningless, 1 = minor errors, 2 = no errors"),
          ("Readable and finished", "0 = repetitive or cut off, 1 = some problems, 2 = clear, ends by itself")]


def text_of(messages: list[dict]) -> str:
    if len(messages) == 1:
        return messages[0]["content"]
    return "\n\n".join(f"{m['role'].upper()}: {m['content']}" for m in messages)


def safe(text: str) -> str:
    """Plain text for a cell: no control characters, and never read as a formula."""
    text = "".join(c for c in text if c in "\n\t" or ord(c) >= 32)
    return "'" + text if text[:1] in "=+-@" else text


def write_sheet(path: Path, rows: list[dict]) -> None:
    book = Workbook()
    sheet = book.active
    sheet.title = "Scores"
    sheet.append(["Code", "Question", "Reference", "Answer", *(f"{name}\n({rule})" for name, rule in RUBRIC)])
    for row in rows:
        sheet.append([row["code"], safe(row["question"]), safe(row["reference"]), safe(row["answer"])])
    for cell in sheet[1]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="1F3864")
    for line in sheet.iter_rows():
        for cell in line:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
    for column, width in zip("ABCDEFG", (8, 45, 35, 90, 22, 22, 22)):
        sheet.column_dimensions[column].width = width
    scores = DataValidation(type="list", formula1='"0,1,2"', allow_blank=True)
    sheet.add_data_validation(scores)
    scores.add(f"E2:G{len(rows) + 1}")
    sheet.freeze_panes = "B2"
    book.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("answers", type=Path, nargs=2, help="sft.sample outputs of the two models")
    parser.add_argument("--prompts", type=Path, default=Path("sft/prompts/human_eval.jsonl"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()

    def read(path):
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    prompts = {p["id"]: p for p in read(args.prompts)}
    items = []
    for path in args.answers:
        answers = {a["id"]: a for a in read(path)}
        if answers.keys() != prompts.keys():
            raise SystemExit(f"{path} does not answer exactly the prompts in {args.prompts}")
        for key, prompt in prompts.items():
            answer = answers[key].get("text", answers[key].get("answer"))
            items.append({"model": path.stem, "id": key, "category": prompt["category"], "answer": answer,
                          "question": text_of(prompt["messages"]), "reference": prompt["reference"]})
    rng = random.Random(args.seed)
    rng.shuffle(items)
    for number, item in enumerate(items, 1):
        item["code"] = f"A{number:02d}"
    for scorer in (1, 2):
        path = args.out_dir / f"scorer_{scorer}.xlsx"
        if path.exists():
            raise SystemExit(f"{path} already exists; it may hold scores")
        write_sheet(path, rng.sample(items, len(items)))
    (args.out_dir / "key.json").write_text(json.dumps(
        {item["code"]: {k: item[k] for k in ("model", "id", "category")} for item in items}, indent=2) + "\n")
    print(f"{len(items)} answers per scorer -> {args.out_dir}")


if __name__ == "__main__":
    main()
