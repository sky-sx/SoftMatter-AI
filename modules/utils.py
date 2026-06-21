"""工具函数模块：通用辅助函数。"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config


def format_retrieved_context(results: list[dict[str, object]]) -> str:
    """将检索结果格式化为可展示的 Markdown 字符串。"""
    if not results:
        return "（未检索到相关知识库内容）"
    lines = []
    for i, r in enumerate(results, 1):
        source = r.get("source", "未知")
        score = r.get("score", 0)
        text = r.get("text", "")
        # 截断过长文本用于展示
        display_text = text[:300] + "..." if len(str(text)) > 300 else text
        lines.append(f"**片段 {i}** | 来源: `{source}` | 相关度: {score:.4f}\n\n{display_text}")
    return "\n\n---\n\n".join(lines)


def check_config() -> str | None:
    """检查配置是否完整，返回错误信息或 None。"""
    if config.USE_LOCAL_MODEL:
        # 本地模型模式：检查模型路径是否存在
        model_path = Path(config.LLM_LOCAL_PATH)
        if not model_path.is_dir():
            return f"本地模型路径不存在：{config.LLM_LOCAL_PATH}"
        if not (model_path / "config.json").exists():
            return f"本地模型路径中未找到 config.json：{config.LLM_LOCAL_PATH}"
        return None
    else:
        # API 模式：检查 API 配置
        try:
            _ = config.LLM_API_KEY
            _ = config.LLM_BASE_URL
            _ = config.LLM_MODEL
            return None
        except RuntimeError as e:
            return str(e)
