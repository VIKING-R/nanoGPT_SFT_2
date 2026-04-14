# scripts_research/train_research_sft.py

from __future__ import annotations
from pathlib import Path
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "packed"

IGNORE_INDEX = -100
PAD_ID = 50256


class PackedSFTDataset(Dataset):
    def __init__(self, path: Path):
        self.items = torch.load(path)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]


def collate_fn(batch):
    max_len = max(len(x["input_ids"]) for x in batch)

    input_ids_list = []
    labels_list = []
    attention_mask_list = []

    for x in batch:
        n = len(x["input_ids"])
        pad_len = max_len - n

        input_ids = torch.cat([
            x["input_ids"],
            torch.full((pad_len,), PAD_ID, dtype=torch.long)
        ])
        labels = torch.cat([
            x["labels"],
            torch.full((pad_len,), IGNORE_INDEX, dtype=torch.long)
        ])
        attention_mask = torch.cat([
            x["attention_mask"],
            torch.zeros(pad_len, dtype=torch.long)
        ])

        input_ids_list.append(input_ids)
        labels_list.append(labels)
        attention_mask_list.append(attention_mask)

    return {
        "input_ids": torch.stack(input_ids_list),
        "labels": torch.stack(labels_list),
        "attention_mask": torch.stack(attention_mask_list),
    }


def compute_loss(model, batch):
    logits, _ = model(batch["input_ids"])
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = batch["labels"][:, 1:].contiguous()

    loss = F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        ignore_index=IGNORE_INDEX
    )
    return loss


def main():
    train_set = PackedSFTDataset(DATA_DIR / "train.pt")
    val_set = PackedSFTDataset(DATA_DIR / "valid.pt")
    test_set = PackedSFTDataset(DATA_DIR / "test.pt")

    train_loader = DataLoader(train_set, batch_size=4, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_set, batch_size=4, shuffle=False, collate_fn=collate_fn)
    test_loader = DataLoader(test_set, batch_size=4, shuffle=False, collate_fn=collate_fn)

    print(f"train samples: {len(train_set)}")
    print(f"valid samples: {len(val_set)}")
    print(f"test samples: {len(test_set)}")

    batch = next(iter(train_loader))
    print("input_ids shape:", batch["input_ids"].shape)
    print("labels shape:", batch["labels"].shape)
    print("attention_mask shape:", batch["attention_mask"].shape)
    print("sanity check passed")


if __name__ == "__main__":
    main()