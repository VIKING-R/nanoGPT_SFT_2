# scripts_research/convert_sft_samples.py

from __future__ import annotations
import json
from pathlib import Path
import torch
import tiktoken

from utils_prompt import build_prompt

ENC = tiktoken.get_encoding("gpt2")
IGNORE_INDEX = -100

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
SPLITS_DIR = DATA_DIR / "splits"
OUT_DIR = DATA_DIR / "packed"

MAX_LEN = 512


def load_jsonl(path: Path):
    data = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data


def encode_sample(sample: dict, max_len: int = MAX_LEN):
    prompt = build_prompt(sample["instruction"], sample["input"])
    answer = sample["output"].strip()

    prompt_ids = ENC.encode(prompt)
    answer_ids = ENC.encode(answer) + [ENC.eot_token]

    input_ids = (prompt_ids + answer_ids)[:max_len]

    labels = [IGNORE_INDEX] * min(len(prompt_ids), max_len)
    remain = max_len - len(labels)
    labels += answer_ids[:remain]

    attention_mask = [1] * len(input_ids)

    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        "meta": {
            "id": sample.get("id", ""),
            "task_type": sample.get("task_type", "unknown"),
            "difficulty": sample.get("difficulty", "unknown"),
        }
    }


def convert_file(in_path: Path, out_path: Path):
    samples = load_jsonl(in_path)
    encoded = [encode_sample(x) for x in samples]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(encoded, out_path)
    print(f"saved {len(encoded)} samples to {out_path}")


def main():
    train_path = SPLITS_DIR / "train.jsonl"
    valid_path = SPLITS_DIR / "valid.jsonl"
    test_path = SPLITS_DIR / "test.jsonl"

    if not train_path.exists():
        raise FileNotFoundError(f"missing file: {train_path}")
    if not valid_path.exists():
        raise FileNotFoundError(f"missing file: {valid_path}")
    if not test_path.exists():
        raise FileNotFoundError(f"missing file: {test_path}")

    convert_file(train_path, OUT_DIR / "train.pt")
    convert_file(valid_path, OUT_DIR / "valid.pt")
    convert_file(test_path, OUT_DIR / "test.pt")


if __name__ == "__main__":
    main()