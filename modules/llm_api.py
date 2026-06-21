"""LLM 调用模块：支持本地模型和 OpenAI-compatible API 两种模式。"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

# --- 本地模型（惰性加载） ---
_local_model: object = None
_local_tokenizer: object = None


def _load_local_model() -> tuple[object, object]:
    """惰性加载本地模型和分词器。"""
    global _local_model, _local_tokenizer
    if _local_model is not None:
        return _local_model, _local_tokenizer

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    model_path = config.LLM_LOCAL_PATH
    _local_tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

    # 根据配置选择量化方式
    quantization = config.LLM_QUANTIZATION
    if quantization == "4bit":
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )
        _local_model = AutoModelForCausalLM.from_pretrained(
            model_path,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
        )
    elif quantization == "8bit":
        bnb_config = BitsAndBytesConfig(load_in_8bit=True)
        _local_model = AutoModelForCausalLM.from_pretrained(
            model_path,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
        )
    else:
        _local_model = AutoModelForCausalLM.from_pretrained(
            model_path,
            dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )
    return _local_model, _local_tokenizer


def _local_chat(messages: list[dict[str, str]], temperature: float = 0.3, max_tokens: int = 2048) -> str:
    """使用本地模型生成回答。"""
    model, tokenizer = _load_local_model()

    # 将 messages 拼接为 Qwen2 格式的 prompt
    prompt_parts: list[str] = []
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        prompt_parts.append(f"<|im_start|>{role}\n{content}<|im_end|>")
    prompt_parts.append("<|im_start|>assistant\n")
    prompt = "\n".join(prompt_parts)

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    import torch
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            temperature=temperature if temperature > 0 else 0.7,
            do_sample=temperature > 0,
            top_p=0.9,
            pad_token_id=tokenizer.eos_token_id,
        )

    # 解码时跳过输入部分
    input_len = inputs.input_ids.shape[1]
    generated_ids = outputs[0][input_len:]
    response = tokenizer.decode(generated_ids, skip_special_tokens=True)
    return response.strip()


def _api_chat(messages: list[dict[str, str]], temperature: float = 0.3, max_tokens: int = 2048) -> str:
    """使用 OpenAI-compatible API 生成回答。"""
    from openai import OpenAI

    client = OpenAI(api_key=config.LLM_API_KEY, base_url=config.LLM_BASE_URL)
    response = client.chat.completions.create(
        model=config.LLM_MODEL,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return response.choices[0].message.content or ""


def chat(messages: list[dict[str, str]], temperature: float = 0.3, max_tokens: int = 2048) -> str:
    """调用大语言模型，返回回答文本。

    Args:
        messages: 消息列表，格式 [{"role": "...", "content": "..."}, ...]
        temperature: 生成温度
        max_tokens: 最大 token 数

    Returns:
        模型回答文本

    Raises:
        RuntimeError: 调用失败时抛出
    """
    try:
        if config.USE_LOCAL_MODEL:
            return _local_chat(messages, temperature, max_tokens)
        else:
            return _api_chat(messages, temperature, max_tokens)
    except Exception as e:
        raise RuntimeError(f"LLM 调用失败：{e}") from e
