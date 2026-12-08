# 配置文件
#
# 所有路径均支持通过环境变量覆盖，便于在不同机器 / 不同目录下复现。
# 读取顺序：真实环境变量优先于 .env（load_dotenv 默认不覆盖已存在的环境变量）。
import os
from pathlib import Path

from dotenv import load_dotenv

_BASE_DIR = Path(__file__).resolve().parent

# 加载 .env（文件不存在时不报错）
load_dotenv(_BASE_DIR / ".env")

# ---------- 模型路径 ----------
# 嵌入模型（BGE-M3，输出 1024 维）
DEFAULT_EMBED_MODEL_PATH = os.getenv(
    "EMBED_MODEL_PATH",
    str(_BASE_DIR / "models" / "bge-m3"),
)

# 交叉编码器重排序模型（bge-reranker-base）
RERANKER_PATH = os.getenv(
    "RERANKER_PATH",
    str(_BASE_DIR / "models" / "bge-reranker-base"),
)

# ---------- 数据与向量库 ----------
# 向量数据库根目录（Milvus Lite 本地库，每个科室一个 .db 目录）
DB_PATH = Path(os.getenv("DB_PATH", str(_BASE_DIR / "db")))

# 全量原始数据集目录（7 个 CSV）
medical_all_data_path = Path(
    os.getenv("DATA_DIR", str(_BASE_DIR / "medical_QA_data"))
)

# ---------- LLM ----------
# 阿里云 DashScope API Key（从环境变量 / .env 读取，切勿硬编码）
DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY")

# ---------- 预留目录（当前流水线未使用，保留以兼容后续扩展） ----------
CHUNKING_DATA_PATH = _BASE_DIR / "chunking" / "data"
PRE_RETRIEVAL_DATA_PATH = _BASE_DIR / "preRetrieval" / "data"
RETRIEVAL_DATA_PATH = _BASE_DIR / "retrieval" / "data"
POST_RETRIEVAL_DATA_PATH = _BASE_DIR / "postRetrieval" / "data"
