# scripts_research/train_research_sft_real.py

from __future__ import annotations
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "source" / "nanogpt"))

from model import GPT  # noqa: E402


# =========================
# paths
# =========================
DATA_DIR = ROOT / "data" / "packed"
CKPT_IN = ROOT / "weights" / "finetuned" / "sft_ckpt_1000.pt"
OUT_DIR = ROOT / "weights" / "research_sft"
OUT_DIR.mkdir(parents=True, exist_ok=True)

BEST_CKPT = OUT_DIR / "best.pt"
LAST_CKPT = OUT_DIR / "last.pt"

# =========================
# train config
# =========================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

BATCH_SIZE = 1
NUM_WORKERS = 0
MAX_EPOCHS = 5
LR = 5e-6
WEIGHT_DECAY = 1e-2
GRAD_CLIP = 1.0
IGNORE_INDEX = -100
PAD_ID = 50256

EVAL_EVERY = 50
LOG_EVERY = 10
EARLY_STOP_PATIENCE = 3

USE_AMP = torch.cuda.is_available()
TRAIN_LAST_K_BLOCKS = 2


class PackedSFTDataset(Dataset):
    def __init__(self, path: Path):
        self.items = torch.load(path, weights_only=False)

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


def move_batch_to_device(batch: dict, device: str) -> dict:
    return {k: v.to(device) for k, v in batch.items()}


def compute_loss(model, batch):
    idx = batch["input_ids"]

    b, t = idx.size()
    if t > model.config.block_size:
        raise ValueError(
            f"sequence length {t} exceeds model block size {model.config.block_size}"
        )

    pos = torch.arange(0, t, dtype=torch.long, device=idx.device)

    tok_emb = model.transformer.wte(idx)
    pos_emb = model.transformer.wpe(pos)
    x = model.transformer.drop(tok_emb + pos_emb)

    for block in model.transformer.h:
        x = block(x)

    x = model.transformer.ln_f(x)
    logits = model.lm_head(x)  # (B, T, V)

    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = batch["labels"][:, 1:].contiguous()

    loss = F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        ignore_index=IGNORE_INDEX,
    )
    return loss


@torch.no_grad()
def evaluate(model, dataloader):
    model.eval()
    losses = []

    for batch in dataloader:
        batch = move_batch_to_device(batch, DEVICE)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=USE_AMP):
            loss = compute_loss(model, batch)
        losses.append(loss.item())

    model.train()
    if not losses:
        return float("inf")
    return sum(losses) / len(losses)


def extract_model_state(ckpt_obj: dict) -> dict:
    if isinstance(ckpt_obj, dict) and "model" in ckpt_obj:
        return ckpt_obj["model"]

    if isinstance(ckpt_obj, dict):
        has_tensor_value = any(torch.is_tensor(v) for v in ckpt_obj.values())
        if has_tensor_value:
            return ckpt_obj

    raise ValueError("无法从 checkpoint 中解析模型权重，请检查 sft_ckpt_1000.pt 的保存格式。")


def maybe_extract_step_epoch(ckpt_obj: dict):
    step = 0
    epoch = 0
    if isinstance(ckpt_obj, dict):
        step = int(ckpt_obj.get("iter_num", ckpt_obj.get("step", 0)))
        epoch = int(ckpt_obj.get("epoch", 0))
    return step, epoch


def freeze_for_low_vram(model, train_last_k_blocks=2):
    for p in model.parameters():
        p.requires_grad = False

    total_blocks = len(model.transformer.h)
    start_idx = max(0, total_blocks - train_last_k_blocks)

    for i in range(start_idx, total_blocks):
        for p in model.transformer.h[i].parameters():
            p.requires_grad = True

    for p in model.transformer.ln_f.parameters():
        p.requires_grad = True

    for p in model.lm_head.parameters():
        p.requires_grad = True

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())

    print(f"trainable params: {trainable:,}")
    print(f"total params: {total:,}")
    print(f"trainable ratio: {trainable / total:.4%}")


def save_checkpoint(path: Path, model, optimizer, epoch: int, step: int, best_val_loss: float):
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "step": step,
            "best_val_loss": best_val_loss,
        },
        path
    )


def main():
    print(f"device: {DEVICE}")
    print(f"train data: {DATA_DIR / 'train.pt'}")
    print(f"valid data: {DATA_DIR / 'valid.pt'}")
    print(f"init checkpoint: {CKPT_IN}")

    if not (DATA_DIR / "train.pt").exists():
        raise FileNotFoundError(f"missing file: {DATA_DIR / 'train.pt'}")
    if not (DATA_DIR / "valid.pt").exists():
        raise FileNotFoundError(f"missing file: {DATA_DIR / 'valid.pt'}")
    if not CKPT_IN.exists():
        raise FileNotFoundError(f"missing checkpoint: {CKPT_IN}")

    train_set = PackedSFTDataset(DATA_DIR / "train.pt")
    valid_set = PackedSFTDataset(DATA_DIR / "valid.pt")

    train_loader = DataLoader(
        train_set,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        collate_fn=collate_fn,
    )
    valid_loader = DataLoader(
        valid_set,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        collate_fn=collate_fn,
    )

    print(f"train samples: {len(train_set)}")
    print(f"valid samples: {len(valid_set)}")

    print("loading model from pretrained gpt2-large architecture...")
    model = GPT.from_pretrained("gpt2-large")
    model.to(DEVICE)

    print("loading SFT checkpoint weights...")
    ckpt_obj = torch.load(CKPT_IN, map_location="cpu", weights_only=False)
    model_state = extract_model_state(ckpt_obj)
    missing, unexpected = model.load_state_dict(model_state, strict=False)

    print(f"missing keys: {len(missing)}")
    print(f"unexpected keys: {len(unexpected)}")
    if missing[:5]:
        print("sample missing keys:", missing[:5])
    if unexpected[:5]:
        print("sample unexpected keys:", unexpected[:5])

    init_step, init_epoch = maybe_extract_step_epoch(ckpt_obj)
    print(f"checkpoint metadata: step={init_step}, epoch={init_epoch}")

    freeze_for_low_vram(model, train_last_k_blocks=TRAIN_LAST_K_BLOCKS)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=LR,
        weight_decay=WEIGHT_DECAY,
        foreach=False,
    )

    scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)

    best_val_loss = float("inf")
    patience_counter = 0
    global_step = 0

    print("running initial validation...")
    init_val_loss = evaluate(model, valid_loader)
    best_val_loss = init_val_loss
    print(f"initial valid loss: {init_val_loss:.4f}")

    save_checkpoint(BEST_CKPT, model, optimizer, epoch=0, step=0, best_val_loss=best_val_loss)
    save_checkpoint(LAST_CKPT, model, optimizer, epoch=0, step=0, best_val_loss=best_val_loss)
    print(f"saved initial best checkpoint to {BEST_CKPT}")
    print(f"saved initial last checkpoint to {LAST_CKPT}")

    for epoch in range(1, MAX_EPOCHS + 1):
        print(f"\n===== epoch {epoch}/{MAX_EPOCHS} =====")
        model.train()

        for batch_idx, batch in enumerate(train_loader, start=1):
            batch = move_batch_to_device(batch, DEVICE)
            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=USE_AMP):
                loss = compute_loss(model, batch)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable_params, GRAD_CLIP)
            scaler.step(optimizer)
            scaler.update()

            global_step += 1

            if global_step % LOG_EVERY == 0:
                print(f"step {global_step} | train loss {loss.item():.4f}")

            if global_step % EVAL_EVERY == 0:
                val_loss = evaluate(model, valid_loader)
                print(f"step {global_step} | valid loss {val_loss:.4f}")

                save_checkpoint(
                    LAST_CKPT,
                    model,
                    optimizer,
                    epoch=epoch,
                    step=global_step,
                    best_val_loss=best_val_loss,
                )

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                    save_checkpoint(
                        BEST_CKPT,
                        model,
                        optimizer,
                        epoch=epoch,
                        step=global_step,
                        best_val_loss=best_val_loss,
                    )
                    print(f"new best! saved to {BEST_CKPT}")
                else:
                    patience_counter += 1
                    print(f"no improvement. patience = {patience_counter}/{EARLY_STOP_PATIENCE}")

                if patience_counter >= EARLY_STOP_PATIENCE:
                    print("early stopping triggered.")
                    final_val_loss = evaluate(model, valid_loader)
                    print(f"final valid loss: {final_val_loss:.4f}")
                    return

        save_checkpoint(
            LAST_CKPT,
            model,
            optimizer,
            epoch=epoch,
            step=global_step,
            best_val_loss=best_val_loss,
        )
        print(f"epoch {epoch} finished. last checkpoint saved.")

    final_val_loss = evaluate(model, valid_loader)
    print(f"\ntraining finished.")
    print(f"final valid loss: {final_val_loss:.4f}")
    print(f"best valid loss: {best_val_loss:.4f}")
    print(f"best checkpoint: {BEST_CKPT}")
    print(f"last checkpoint: {LAST_CKPT}")


if __name__ == "__main__":
    main()