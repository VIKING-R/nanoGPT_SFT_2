from __future__ import annotations
import json
import numpy as np
import tiktoken
from pathlib import Path
from tqdm import tqdm
import sys


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT))
from scripts.paths import SPLITS_DIR, PROCESSED_DIR


# SFT统一指令模板
PROMPT_TEMPLATE = """### 指令：{instruction}
### 输入：{input}
### 输出：{output}"""

# 推理时的前缀模板
INFER_PREFIX_TEMPLATE = """### 指令：{instruction}
### 输入：{input}
### 输出："""


ENCODER = tiktoken.get_encoding("gpt2")
EOT_TOKEN = ENCODER.eot_token  


def load_jsonl(path: Path) -> list[dict]:
    """加载JSONL文件"""
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line.strip()) for line in f if line.strip()]

def process_sample(sample: dict) -> list[int]:
    """处理单条样本，拼接模板+tokenize，添加结束符"""
    # 拼接完整的SFT模板
    full_text = PROMPT_TEMPLATE.format(
        instruction=sample["instruction"],
        input=sample["input"],
        output=sample["output"]
    )
    # tokenize + 添加结束符
    tokens = ENCODER.encode(full_text) + [EOT_TOKEN]
    return tokens

def main():
    # 1. 加载数据集
    train_data = load_jsonl(SPLITS_DIR / "train.jsonl")
    val_data = load_jsonl(SPLITS_DIR / "valid.jsonl")
    print(f"加载训练集: {len(train_data)} 条, 验证集: {len(val_data)} 条")

    # 2. 处理所有样本
    train_tokens = []
    for sample in tqdm(train_data, desc="处理训练集"):
        train_tokens.extend(process_sample(sample))
    
    val_tokens = []
    for sample in tqdm(val_data, desc="处理验证集"):
        val_tokens.extend(process_sample(sample))

    # 3. 转换为numpy数组
    train_arr = np.array(train_tokens, dtype=np.uint16)
    val_arr = np.array(val_tokens, dtype=np.uint16)

    # 4. 保存
    train_arr.tofile(PROCESSED_DIR / "train.bin")
    val_arr.tofile(PROCESSED_DIR / "val.bin")

    # 5. 保存模板配置
    template_config = {
        "prompt_template": PROMPT_TEMPLATE,
        "infer_prefix_template": INFER_PREFIX_TEMPLATE,
        "eot_token": EOT_TOKEN,
        "vocab_size": ENCODER.n_vocab
    }
    with (PROCESSED_DIR / "sft_template.json").open("w", encoding="utf-8") as f:
        json.dump(template_config, f, ensure_ascii=False, indent=2)

    print("="*50)
    print(f"数据预处理完成！")
    print(f"训练集token总数: {len(train_arr):,}")
    print(f"验证集token总数: {len(val_arr):,}")
    print(f"文件保存路径: {PROCESSED_DIR}")
    print("="*50)

if __name__ == "__main__":
    main()