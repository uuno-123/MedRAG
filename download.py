# 模型下载脚本
#
# 用法：
#   python download.py                # 下载代码中使用的两个模型
#   python download.py BAAI/bge-m3    # 仅下载指定模型
#
# 模型默认下载到项目内 ./models，可用环境变量 MODELS_DIR 覆盖。
# 目录名与 config.py 的默认值一致（./models/bge-m3、./models/bge-reranker-base），
# 因此下载完成后无需额外配置；若使用了自定义目录，脚本会打印实际路径并提示如何配置。
import os
import sys
from pathlib import Path

from modelscope import snapshot_download

MODELS_DIR = Path(
    os.getenv("MODELS_DIR", str(Path(__file__).resolve().parent / "models"))
)

DEFAULT_MODELS = ("BAAI/bge-m3", "BAAI/bge-reranker-base")

# ModelScope 模型 ID → 本地目录名（与 config.py 默认路径保持一致）
MODEL_DIR_NAMES = {
    "BAAI/bge-m3": "bge-m3",
    "BAAI/bge-reranker-base": "bge-reranker-base",
}

# 需要覆盖的配置项（配置默认值见 config.py）
MODEL_ENV_VARS = {
    "BAAI/bge-m3": "EMBED_MODEL_PATH",
    "BAAI/bge-reranker-base": "RERANKER_PATH",
}


def download(model_id: str) -> str:
    """下载模型，返回模型实际所在目录。"""
    local_name = MODEL_DIR_NAMES.get(model_id, model_id.split("/")[-1])
    target = MODELS_DIR / local_name
    target.parent.mkdir(parents=True, exist_ok=True)

    try:
        # 新版 modelscope 支持 local_dir：文件直接落到目标目录，目录结构干净
        path = snapshot_download(model_id, local_dir=str(target))
    except TypeError:
        # 旧版 modelscope 没有 local_dir 参数，退回缓存目录方式
        path = snapshot_download(model_id, cache_dir=str(MODELS_DIR))

    print(f"{model_id} -> {path}")
    if Path(path).resolve() != target.resolve():
        env_name = MODEL_ENV_VARS.get(model_id, "EMBED_MODEL_PATH / RERANKER_PATH")
        print(f"  提示：实际目录与默认路径不同，请在 .env 中设置 {env_name}={path}")
    return path


if __name__ == "__main__":
    targets = sys.argv[1:] or list(DEFAULT_MODELS)
    for mid in targets:
        download(mid)
