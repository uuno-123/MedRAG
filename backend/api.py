# 实现 web 接口
#
# 启动方式（任选其一，均在项目根目录执行）：
#   python backend/api.py
#   python -m backend.api
#   uvicorn backend.api:app --host 127.0.0.1 --port 8080
import sys
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# 必须在导入 main 之前，把项目根目录与 backend 目录加入 sys.path，
# 这样 main.py 内部的 `import config / util / milvus` 才能从任意入口正常解析。
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_BACKEND_DIR = Path(__file__).resolve().parent
for _p in (str(_PROJECT_ROOT), str(_BACKEND_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from main import index_medical_to_milvus, query_medical  # noqa: E402

# 创建 FastAPI 的应用实例
app = FastAPI(title="医疗问答 API")

# 允许前端跨域访问（建议仅本地/内网使用，详见 docs/SECURITY.md）
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# 重建向量数据库
@app.post("/api/rebuild-index")
def rebuild_index() -> dict:
    try:
        count = index_medical_to_milvus()
        return {
            "ok": True,
            "message": f"索引构建完成，写入 milvus {count} 条数据",
        }
    except Exception as e:  # noqa: BLE001
        print(f"构建索引失败: {e}")
        raise HTTPException(status_code=500, detail="索引构建失败，请重试")


# 构建医疗问答接口的请求体
class AskRequest(BaseModel):
    question: str


# 发送医疗问答
@app.post("/api/ask")
def ask_question(payload: AskRequest) -> dict:
    q = payload.question
    if not q:
        raise HTTPException(status_code=400, detail="问题不能为空")
    try:
        return query_medical(q)
    except Exception as e:  # noqa: BLE001
        print(f"问答处理失败: {e}")
        raise HTTPException(status_code=500, detail="请检查一下向量索引是否构建成功")


if __name__ == "__main__":
    # 直接传入 app 对象，避免 "api:app" 字符串目标与包结构不匹配
    uvicorn.run(app=app, host="127.0.0.1", port=8080, reload=False)
