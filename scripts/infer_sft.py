import json
import sys
import torch
import tiktoken
from pathlib import Path

# 导入路径
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "source" / "nanogpt"))

from scripts.paths import PROCESSED_DIR, FINETUNED_WEIGHTS_DIR, INFER_LOGS_DIR
from model import GPT, GPTConfig


# 权重路径
CKPT_PATH = FINETUNED_WEIGHTS_DIR / "sft_ckpt_1000.pt"
# 模板配置路径
TEMPLATE_CONFIG_PATH = PROCESSED_DIR / "sft_template.json"
# 生成参数
MAX_NEW_TOKENS = 100  # 生成的最大长度
TEMPERATURE = 0.4     # 温度
TOP_K = 20        #  top-k采样
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def main():
    # 1. 加载模板配置
    with TEMPLATE_CONFIG_PATH.open("r", encoding="utf-8") as f:
        template_config = json.load(f)
    infer_prefix = template_config["infer_prefix_template"]
    eot_token = template_config["eot_token"]

    # 2. 初始化tokenizer
    enc = tiktoken.get_encoding("gpt2")

    # 3. 初始化模型
    model_config = GPTConfig(
        n_layer=36, n_head=20, n_embd=1280,
        block_size=1024, bias=True, dropout=0.0,
        vocab_size=50257
    )
    model = GPT(model_config)

    # 4. 加载微调后的权重
    print(f"正在加载微调权重: {CKPT_PATH}")
    checkpoint = torch.load(CKPT_PATH, map_location=DEVICE, weights_only=True)
    model.load_state_dict(checkpoint["model"])
    model.to(DEVICE)
    model.eval()

    # 5. 初始化日志文件
    os.makedirs(INFER_LOGS_DIR, exist_ok=True)
    log_file = INFER_LOGS_DIR / f"infer_log_{int(time.time())}.txt"

    def log_print(s: str):
        print(s)
        with log_file.open("a", encoding="utf-8") as f:
            f.write(s + "\n")

    log_print("="*60)
    log_print("SFT模型推理验证启动")
    log_print(f"模型权重: {CKPT_PATH}")
    log_print(f"设备: {DEVICE}")
    log_print("="*60)

    # 6. 交互式推理
    while True:
        print("\n" + "-"*50)
        # 输入
        instruction = input("请输入指令（输入quit退出）: ").strip()
        if instruction.lower() == "quit":
            break
        input_text = input("请输入输入内容: ").strip()

        # 拼接推理前缀
        prompt = infer_prefix.format(
            instruction=instruction,
            input=input_text
        )
        log_print(f"\n【输入Prompt】:\n{prompt}")

        # tokenize
        input_ids = enc.encode(prompt)
        input_tensor = torch.tensor(input_ids, dtype=torch.long, device=DEVICE).unsqueeze(0)

        # 生成
        with torch.no_grad():
            with torch.amp.autocast(device_type=DEVICE, dtype=torch.float16):
                output_ids = model.generate(
                    input_tensor,
                    max_new_tokens=MAX_NEW_TOKENS,
                    temperature=TEMPERATURE,
                    top_k=TOP_K,
                    #stop_token=eot_token
                )

        # 解码输出
        output_text = enc.decode(output_ids[0].tolist())
        # 提取生成的输出部分
        generated_output = output_text[len(prompt):].strip()
        log_print(f"模型输出:\n{generated_output}")
        
        
    log_print("\n推理结束，日志已保存至: " + str(log_file))

if __name__ == "__main__":
    import os
    import time
    main()