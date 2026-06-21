"""项目配置模块：从 .env 读取环境变量，提供全局配置。"""

import os
from pathlib import Path
from dotenv import load_dotenv

# 加载 .env 文件
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


def _optional_env(key: str, default: str = "") -> str:
    """读取可选环境变量。"""
    return os.getenv(key, default).strip()


# --- LLM 模式选择 ---
# 优先使用本地模型路径；如果设置了 LLM_LOCAL_PATH 则使用本地模型，否则使用 API
LLM_LOCAL_PATH = _optional_env("LLM_LOCAL_PATH", "")
USE_LOCAL_MODEL = LLM_LOCAL_PATH != "" and Path(LLM_LOCAL_PATH).is_dir()

if not USE_LOCAL_MODEL:
    # --- API 模式配置 ---
    def _require_env(key: str) -> str:
        value = os.getenv(key, "").strip()
        if not value or value == "your_api_key_here":
            raise RuntimeError(
                f"缺少环境变量 {key}，请检查 .env 文件是否正确配置。\n"
                f"可参考 .env.example 文件进行配置。"
            )
        return value

    LLM_API_KEY = _require_env("LLM_API_KEY")
    LLM_BASE_URL = _require_env("LLM_BASE_URL")
    LLM_MODEL = _require_env("LLM_MODEL")
else:
    LLM_API_KEY = ""
    LLM_BASE_URL = ""
    LLM_MODEL = os.path.basename(str(LLM_LOCAL_PATH))

# --- 本地模型推理配置 ---
LLM_MAX_NEW_TOKENS = int(_optional_env("LLM_MAX_NEW_TOKENS", "2048"))
LLM_TEMPERATURE = float(_optional_env("LLM_TEMPERATURE", "0.3"))

# 量化方式：4bit / 8bit / none（默认 4bit），仅本地模型有效
_quant = _optional_env("LLM_QUANTIZATION", "4bit").lower()
if _quant not in ("4bit", "8bit", "none"):
    _quant = "4bit"
LLM_QUANTIZATION = _quant

# --- RAG 配置 ---
KNOWLEDGE_BASE_DIR = BASE_DIR / "knowledge_base"
INDEX_CACHE_DIR = BASE_DIR / ".index_cache"
DEFAULT_TOP_K = 3
CHUNK_SIZE = 300  # 文本切分大约每块的字数

# --- 应用配置 ---
APP_TITLE = "SoftMatter-AI 软物质材料智能学习助手"
APP_ICON = "🔬"
