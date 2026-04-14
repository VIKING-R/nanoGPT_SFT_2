# scripts_research/export_eval_csv.py

from __future__ import annotations
import json
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IN_PATH = ROOT / "outputs" / "eval_compare_results.jsonl"
OUT_PATH = ROOT / "outputs" / "eval_compare_results_for_label.csv"


def load_jsonl(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main():
    rows = load_jsonl(IN_PATH)

    with OUT_PATH.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "id",
            "eval_group",
            "task_type",
            "difficulty",
            "instruction",
            "input",
            "gold_output",
            "model_name",
            "answer",
            "valid_output",
            "format_ok",
            "fact_ok",
            "notes",
        ])

        for r in rows:
            writer.writerow([
                r["id"], r["eval_group"], r["task_type"], r["difficulty"],
                r["instruction"], r["input"], r["gold_output"],
                "old", r["old_answer"], "", "", "", ""
            ])
            writer.writerow([
                r["id"], r["eval_group"], r["task_type"], r["difficulty"],
                r["instruction"], r["input"], r["gold_output"],
                "new", r["new_answer"], "", "", "", ""
            ])

    print(f"saved csv to {OUT_PATH}")


if __name__ == "__main__":
    main()