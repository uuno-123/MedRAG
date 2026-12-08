# 工具文件
#
# 说明：llama_index 属于较重的可选依赖，这里在函数内部延迟导入，
#       使模块可在未安装 llama_index 的环境中正常导入（便于单元测试）。
import json
from pathlib import Path
from typing import TYPE_CHECKING, Optional

import config

if TYPE_CHECKING:  # 仅用于类型检查，运行期不导入
    from llama_index.core.base.embeddings.base import BaseEmbedding
    from llama_index.core.base.llms.base import BaseLLM


# 1. 创建并返回向量模型的实例
def get_embed_model(model_path: str = config.DEFAULT_EMBED_MODEL_PATH) -> "BaseEmbedding":
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding

    return HuggingFaceEmbedding(model_name=model_path)


# 2. 从 JSON 文件中获取数据
def load_records(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


# 3. 创建 LLM 的实例
def get_dashscope_llm(model_name: Optional[str] = None) -> "BaseLLM":
    from llama_index.llms.dashscope import DashScope, DashScopeGenerationModels

    api_key = config.DASHSCOPE_API_KEY
    if not api_key:
        raise RuntimeError(
            "未配置 DASHSCOPE_API_KEY：请在项目根目录的 .env 中设置该变量后重试。"
        )

    if model_name is None:
        model_name = DashScopeGenerationModels.QWEN_PLUS

    return DashScope(model_name=model_name, api_key=api_key)
