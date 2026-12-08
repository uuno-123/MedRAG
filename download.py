# 模型下载脚本
#
# 用法：
#   python download.py                # 下载代码中使用的两个模型
#   python download.py BAAI/bge-m3    # 仅下载指定模型
#
# 模型默认下载到项目内 ./models，可用环境变量 MODELS_DIR 覆盖。
import os
import sys
from pathlib import Path

from modelscope import snapshot_download

MODELS_DIR = Path(
    os.getenv("MODELS_DIR", str(Path(__file__).resolve().parent / "models"))
)

DEFAULT_MODELS = ("BAAI/bge-m3", "BAAI/bge-reranker-base")


def download(model_id: str) -> str:
    path = snapshot_download(model_id, cache_dir=str(MODELS_DIR))
    print(f"{model_id} -> {path}")
    return path


if __name__ == "__main__":
    targets = sys.argv[1:] or list(DEFAULT_MODELS)
    for mid in targets:
        download(mid)
