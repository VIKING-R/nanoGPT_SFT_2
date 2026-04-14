# scripts_research/utils_prompt.py

PROMPT_TEMPLATE = """### 指令：
{instruction}

### 输入：
{input}

### 输出：
"""

def build_prompt(instruction: str, input_text: str) -> str:
    instruction = instruction.strip()
    input_text = input_text.strip()
    return PROMPT_TEMPLATE.format(
        instruction=instruction,
        input=input_text
    )