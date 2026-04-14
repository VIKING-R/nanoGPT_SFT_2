# scripts_research/infer_research.py

from __future__ import annotations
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

MAX_NEW_TOKENS = 80
TEMPERATURE = 0.1
TOP_K = 5


def extract_model_state(ckpt_obj: dict) -> dict:
    if isinstance(ckpt_obj, dict) and "model" in ckpt_obj:
        return ckpt_obj["model"]

    if isinstance(ckpt_obj, dict):
        has_tensor_value = any(torch.is_tensor(v) for v in ckpt_obj.values())
        if has_tensor_value:
            return ckpt_obj

    raise ValueError("无法从 checkpoint 中解析模型权重。")


def load_model(ckpt_path: Path):
    if not ckpt_path.exists():
        raise FileNotFoundError(f"missing checkpoint: {ckpt_path}")

    print("loading base architecture from gpt2-large ...")
    model = GPT.from_pretrained("gpt2-large")

    print(f"loading checkpoint: {ckpt_path}")
    ckpt_obj = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model_state = extract_model_state(ckpt_obj)

    missing, unexpected = model.load_state_dict(model_state, strict=False)
    print(f"missing keys: {len(missing)}")
    print(f"unexpected keys: {len(unexpected)}")

    model.eval()
    model.to(DEVICE)
    return model


@torch.no_grad()
def generate_text(model, prompt: str, max_new_tokens: int = MAX_NEW_TOKENS):
    input_ids = ENC.encode(prompt)
    x = torch.tensor(input_ids, dtype=torch.long, device=DEVICE).unsqueeze(0)

    y = model.generate(
        x,
        max_new_tokens=max_new_tokens,
        temperature=TEMPERATURE,
        top_k=TOP_K,
    )

    out_ids = y[0].tolist()
    out_text = ENC.decode(out_ids)
    return out_text


def extract_answer(full_text: str, prompt: str) -> str:
    if full_text.startswith(prompt):
        ans = full_text[len(prompt):]
    else:
        ans = full_text

    ans = ans.replace("<|endoftext|>", "")

    stop_markers = [
        "### 指令：",
        "### 输入：",
        "### 输出：",
    ]
    for marker in stop_markers:
        if marker in ans:
            ans = ans.split(marker)[0]

    return ans.strip()


def run_once(model, title: str, instruction: str, input_text: str):
    prompt = build_prompt(instruction, input_text)
    full_text = generate_text(model, prompt)
    answer = extract_answer(full_text, prompt)

    print("\n" + "=" * 100)
    print(title)
    print("=" * 100)
    print("PROMPT:")
    print(prompt)
    print("-" * 100)
    print("ANSWER:")
    print(answer if answer else "[EMPTY]")


def main():
    print("请选择模型：")
    print("1 = old (sft_ckpt_1000.pt)")
    print("2 = new (research_sft/best.pt)")
    print("3 = both")

    mode = input("输入 1 / 2 / 3: ").strip()

    instruction = input("\n请输入 instruction（多行可用 || 代替换行）:\n").strip()
    input_text = input("\n请输入 input（多行可用 || 代替换行）:\n").strip()

    instruction = instruction.replace("||", "\n")
    input_text = input_text.replace("||", "\n")

    if mode == "1":
        model_old = load_model(OLD_CKPT)
        run_once(model_old, "OLD MODEL", instruction, input_text)

    elif mode == "2":
        model_new = load_model(NEW_CKPT)
        run_once(model_new, "NEW MODEL", instruction, input_text)

    elif mode == "3":
        model_old = load_model(OLD_CKPT)
        run_once(model_old, "OLD MODEL", instruction, input_text)

        model_new = load_model(NEW_CKPT)
        run_once(model_new, "NEW MODEL", instruction, input_text)

    else:
        print("无效输入，请输入 1 / 2 / 3")


if __name__ == "__main__":
    main()