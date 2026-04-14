import os
import sys
import time
import math
import pickle
from pathlib import Path
from contextlib import nullcontext

# 导入路径
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "source" / "nanogpt"))

from scripts.paths import (
    PROCESSED_DIR, FINETUNED_WEIGHTS_DIR, 
    TRAIN_LOGS_DIR, SOURCE_DIR, PRETRAINED_WEIGHTS_DIR
)

# 模型配置
out_dir = str(FINETUNED_WEIGHTS_DIR)  # 微调权重保存路径
eval_interval = 200  # 每200步验证一次
log_interval = 20    # 每20步打印日志
eval_iters = 50      # 验证的迭代次数
eval_only = False    
always_save_checkpoint = True  # 每次验证都保存权重
init_from = "gpt2-large"  

# 数据配置
dataset_dir = str(PROCESSED_DIR)
gradient_accumulation_steps = 4  
batch_size = 2                    
block_size = 512                  

# 模型超参
n_layer = 36
n_head = 20
n_embd = 1280
dropout = 0.0  
bias = True    

# 优化器配置
learning_rate = 1e-5
max_iters = 2000  # 训练总步数
weight_decay = 0.01
beta1 = 0.9
beta2 = 0.95
grad_clip = 1.0   # 梯度裁剪

# 学习率衰减
decay_lr = True
warmup_iters = 100
lr_decay_iters = max_iters
min_lr = 1e-6

# 系统配置
device = "cuda"  # GPU训练
dtype = "float16"  
compile = False  

# 初始化日志文件
os.makedirs(TRAIN_LOGS_DIR, exist_ok=True)
log_file = TRAIN_LOGS_DIR / f"train_log_{int(time.time())}.txt"

def log_print(s: str):
    """同时打印到控制台和日志文件"""
    print(s)
    with log_file.open("a", encoding="utf-8") as f:
        f.write(s + "\n")

# 导入nanoGPT
from model import GPT, GPTConfig


seed = 42
os.environ['PYTHONHASHSEED'] = str(seed)
import torch
import numpy as np
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


ptdtype = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[dtype]
ctx = nullcontext() if device == 'cpu' else torch.amp.autocast(device_type=device, dtype=ptdtype)
scaler = torch.cuda.amp.GradScaler(enabled=(dtype == 'float16'))


def get_batch(split):
    if split == 'train':
        data = np.memmap(os.path.join(dataset_dir, 'train.bin'), dtype=np.uint16, mode='r')
    else:
        data = np.memmap(os.path.join(dataset_dir, 'val.bin'), dtype=np.uint16, mode='r')
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([torch.from_numpy((data[i:i+block_size]).astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy((data[i+1:i+1+block_size]).astype(np.int64)) for i in ix])
    if device == 'cuda':
        x, y = x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
    else:
        x, y = x.to(device), y.to(device)
    return x, y

@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            with ctx:
                logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out

def get_lr(it):
    """学习率预热+余弦衰减"""
    if it < warmup_iters:
        return learning_rate * it / warmup_iters
    if it > lr_decay_iters:
        return min_lr
    decay_ratio = (it - warmup_iters) / (lr_decay_iters - warmup_iters)
    assert 0 <= decay_ratio <= 1
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (learning_rate - min_lr)


if __name__ == "__main__":
    log_print("="*60)
    log_print(f"nanoGPT SFT 微调启动")
    log_print(f"项目根目录: {PROJECT_ROOT}")
    log_print(f"数据集路径: {dataset_dir}")
    log_print(f"权重保存路径: {out_dir}")
    log_print(f"日志保存路径: {TRAIN_LOGS_DIR}")
    log_print(f"设备: {device}, 精度: {dtype}")
    log_print(f"模型: {init_from}, 批次大小: {batch_size}, 梯度累积: {gradient_accumulation_steps}")
    log_print("="*60)

    # 初始化模型配置
    model_args = dict(
        n_layer=n_layer, n_head=n_head, n_embd=n_embd,
        block_size=block_size, bias=bias, dropout=dropout,
        vocab_size=50257  # GPT2原生词表大小
    )

    # 加载GPT2-large预训练权重
    log_print(f"正在加载 {init_from} 预训练权重...")
    model = GPT.from_pretrained(init_from, dict(dropout=0.0))
    model.configure_optimizers(weight_decay, learning_rate, (beta1, beta2), device)
    model.to(device)

    # 编译模型
    if compile:
        log_print("正在编译模型...")
        model = torch.compile(model)

    # 初始化优化器
    optimizer = model.configure_optimizers(weight_decay, learning_rate, (beta1, beta2), device)

    # 训练循环
    iter_num = 0
    best_val_loss = 1e9
    X, Y = get_batch('train')
    t0 = time.time()

    log_print("训练开始！")
    while True:
        # 设置学习率
        lr = get_lr(iter_num) if decay_lr else learning_rate
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr

        # 验证与保存
        if iter_num % eval_interval == 0:
            losses = estimate_loss()
            log_print(f"step {iter_num}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}, lr {lr:.8f}")
            
            # 保存最优权重
            if losses['val'] < best_val_loss or always_save_checkpoint:
                best_val_loss = losses['val']
                if iter_num > 0:
                    checkpoint = {
                        'model': model.state_dict(),
                        'optimizer': optimizer.state_dict(),
                        'model_args': model_args,
                        'iter_num': iter_num,
                        'best_val_loss': best_val_loss,
                    }
                    save_path = os.path.join(out_dir, f'sft_ckpt_{iter_num}.pt')
                    torch.save(checkpoint, save_path)
                    log_print(f"权重已保存至: {save_path}")
                    # 同时保存最终权重的副本，方便推理
                    torch.save(model.state_dict(), os.path.join(out_dir, 'gpt2-large-sft-final.pt'))

        if iter_num == 0 and eval_only:
            break

        # 前向传播与梯度累积
        for micro_step in range(gradient_accumulation_steps):
            with ctx:
                logits, loss = model(X, Y)
                loss = loss / gradient_accumulation_steps
            X, Y = get_batch('train')
            scaler.scale(loss).backward()

        # 梯度裁剪与优化器更新
        if grad_clip != 0.0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)

        # 日志打印
        t1 = time.time()
        dt = t1 - t0
        t0 = t1
        if iter_num % log_interval == 0:
            lossf = loss.item() * gradient_accumulation_steps
            log_print(f"step {iter_num}: loss {lossf:.4f}, 耗时 {dt*1000:.2f}ms")

        iter_num += 1
        if iter_num > max_iters:
            break

    log_print("="*60)
    log_print(f"训练完成！最终权重已保存至: {out_dir}/gpt2-large-sft-final.pt")
    log_print(f"日志文件: {log_file}")
    log_print("="*60)