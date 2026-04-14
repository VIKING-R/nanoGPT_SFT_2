# scripts_research/inspect_packed_sample.py

from __future__ import annotations
from pathlib import Path
import torch
import tiktoken

ROOT = Path(__file__).resolve().parents[1]
PACKED_DIR = ROOT / "data" / "packed"

ENC = tiktoken.get_encoding("gpt2")
IGNORE_INDEX = -100


def decode_ids(ids):
    ids = [int(x) for x in ids]
    return ENC.decode(ids)


def main():
    data = torch.load(PACKED_DIR / "train.pt")
    sample = data[0]

    input_ids = sample["input_ids"].tolist()
    labels = sample["labels"].tolist()

    valid_label_ids = [x for x in labels if x != IGNORE_INDEX]

    print("=" * 80)
    print("META:")
    print(sample["meta"])

    print("=" * 80)
    print("FULL INPUT TEXT:")
    print(decode_ids(input_ids))

    print("=" * 80)
    print("ANSWER TOKENS ONLY:")
    print(decode_ids(valid_label_ids))

    print("=" * 80)
    print("LENGTH INFO:")
    print("input length:", len(input_ids))
    print("label length:", len(labels))
    print("supervised tokens:", len(valid_label_ids))
    print("ignored tokens:", sum(1 for x in labels if x == IGNORE_INDEX))


if __name__ == "__main__":
    main()