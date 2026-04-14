# scripts_research/eval_compare_generate.py

from __future__ import annotations
import json
import sys
from pathlib import Path

import torch
import tiktoken

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "source" / "nanogpt"))

from model import GPT  # noqa: E402
from utils_prompt import build_prompt  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
ENC = tiktoken.get_encoding("gpt2")

OLD_CKPT = ROOT / "weights" / "finetuned" / "sft_ckpt_1000.pt"
NEW_CKPT = ROOT / "weights" / "research_sft" / "best.pt"

IN_PATH = ROOT / "outputs" / "eval_sample_20.jsonl"
OUT_PATH = ROOT / "outputs" / "eval_compare_results.jsonl"

MAX_NEW_TOKENS = 80
TEMPERATURE = 0.1
TOP_K = 5


def load_jsonl(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def extract_model_state(ckpt_obj: dict) -> dict:
    if isinstance(ckpt_obj, dict) and "model" in ckpt_obj:
        return ckpt_obj["model"]
    if isinstance(ckpt_obj, dict):
        has_tensor_value = any(torch.is_tensor(v) for v in ckpt_obj.values())
        if has_tensor_value:
            return ckpt_obj
    raise ValueError("无法从 checkpoint 中解析模型权重。")


def load_model(ckpt_path: Path):
    model = GPT.from_pretrained("gpt2-large")
    ckpt_obj = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model_state = extract_model_state(ckpt_obj)
    model.load_state_dict(model_state, strict=False)
    model.eval()
    model.to(DEVICE)
    return model


@torch.no_grad()
def generate_answer(model, instruction: str, input_text: str):
    prompt = build_prompt(instruction, input_text)
    input_ids = ENC.encode(prompt)
    x = torch.tensor(input_ids, dtype=torch.long, device=DEVICE).unsqueeze(0)

    y = model.generate(
        x,
        max_new_tokens=MAX_NEW_TOKENS,
        temperature=TEMPERATURE,
        top_k=TOP_K,
    )

    full_text = ENC.decode(y[0].tolist())

    if full_text.startswith(prompt):
        ans = full_text[len(prompt):]
    else:
        ans = full_text

    ans = ans.replace("<|endoftext|>", "")
    for marker in ["### 指令：", "### 输入：", "### 输出："]:
        if marker in ans:
            ans = ans.split(marker)[0]

    return ans.strip()


def main():
    samples = load_jsonl(IN_PATH)

    print("loading old model...")
    model_old = load_model(OLD_CKPT)

    print("loading new model...")
    model_new = load_model(NEW_CKPT)

    results = []
    for i, s in enumerate(samples, start=1):
        instruction = s["instruction"]
        input_text = s["input"]

        old_answer = generate_answer(model_old, instruction, input_text)
        new_answer = generate_answer(model_new, instruction, input_text)

        result = {
            "id": s.get("id", ""),
            "eval_group": s.get("eval_group", ""),
            "task_type": s.get("task_type", ""),
            "difficulty": s.get("difficulty", ""),
            "instruction": instruction,
            "input": input_text,
            "gold_output": s.get("output", ""),
            "old_answer": old_answer,
            "new_answer": new_answer,
        }
        results.append(result)
        print(f"[{i}/{len(samples)}] done: {result['id']}")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8") as f:
        for row in results:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"saved results to {OUT_PATH}")


if __name__ == "__main__":
    main()