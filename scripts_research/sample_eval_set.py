# scripts_research/sample_eval_set.py

from __future__ import annotations
import json
import random
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[1]
TEST_PATH = ROOT / "data" / "splits" / "test.jsonl"
OUT_PATH = ROOT / "outputs" / "eval_sample_20.jsonl"

TARGET_PER_TYPE = 5
SEED = 42

TASK_CANDIDATES = {
    "causal": ["causal_reasoning"],
    "temporal": ["temporal_reasoning"],
    "relation": ["relation_reasoning"],
    "multi_hop": ["multi_hop_reasoning"],
}


def load_jsonl(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main():
    random.seed(SEED)

    data = load_jsonl(TEST_PATH)
    grouped = defaultdict(list)

    for x in data:
        task_type = x.get("task_type", "")
        for short_name, full_names in TASK_CANDIDATES.items():
            if task_type in full_names:
                grouped[short_name].append(x)

    selected = []
    for short_name in ["causal", "temporal", "relation", "multi_hop"]:
        pool = grouped[short_name]
        if len(pool) < TARGET_PER_TYPE:
            raise ValueError(f"{short_name} 样本不足，只有 {len(pool)} 条")
        chosen = random.sample(pool, TARGET_PER_TYPE)
        for item in chosen:
            item = dict(item)
            item["eval_group"] = short_name
            selected.append(item)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8") as f:
        for row in selected:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"saved {len(selected)} samples to {OUT_PATH}")
    for short_name in ["causal", "temporal", "relation", "multi_hop"]:
        print(f"{short_name}: {TARGET_PER_TYPE}")


if __name__ == "__main__":
    main()