# 开发指南（DEVELOPMENT）

## 1. 开发环境

- Python 3.10 ~ 3.12（推荐 3.12）
- Node.js 18+（前端）
- 可选 GPU（CUDA）

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## 2. 目录约定

| 目录 | 是否入库 | 说明 |
|---|---|---|
| `backend/` | ✅ | 后端源码 |
| `frontend/`（除 `node_modules`、`dist`） | ✅ | 前端源码 |
| `docs/`、`tests/` | ✅ | 文档与测试 |
| `medical_QA_data/` | ❌ | 原始数据 CSV，需自行准备，不入库 |
| `db/` | ❌ | Milvus Lite 向量库，体积大，不入库 |
| `models/` | ❌ | 模型权重，不入库 |
| `.env` | ❌ | 含密钥，不入库（`.env.example` 入库） |

## 3. 启动

```bash
# 后端（任选其一，均在项目根目录）
python backend/api.py
python -m backend.api
uvicorn backend.api:app --reload --port 8080

# 前端
cd frontend && npm run dev
```

> `backend/api.py` 在导入 `main` 之前会把「项目根 + backend」加入 `sys.path`，`main.py` 自身也会做一次，保证任意入口都能正确解析 `config / util / milvus`。

## 4. 运行测试

```bash
python -m unittest discover -s tests -v
```

测试只依赖 `numpy / pandas` 等轻量库，**不需要**模型文件、网络或向量库（外部能力用 Mock）。

## 5. 诊断向量库

```bash
python diag_search.py
```

该脚本会：切换科室库、列出 collections、打印字段与索引、抽样读取一条记录、执行一次向量检索。需要 `pymilvus` 与可用的 `db/`。

## 6. 重建索引

```bash
# 方式一：接口
curl -X POST http://127.0.0.1:8080/api/rebuild-index

# 方式二：脚本
python -c "import sys; sys.path.insert(0,'.'); from backend.main import index_medical_to_milvus; print(index_medical_to_milvus())"
```

## 7. 常见问题

### 7.1 `ModuleNotFoundError: No module named 'backend' / 'config'`
请从**项目根目录**启动，或使用 `python -m backend.api`。自定义脚本需自行把 `项目根` 与 `backend` 加入 `sys.path`。

### 7.2 找不到模型
设置环境变量，或把模型放到默认目录：

```bash
EMBED_MODEL_PATH=/path/to/bge-m3
RERANKER_PATH=/path/to/bge-reranker-base
```

### 7.3 `未配置 DASHSCOPE_API_KEY`
在 `.env` 中填写 `DASHSCOPE_API_KEY`。

### 7.4 Windows 重建库报 `WinError 183` / `manifest.json`
代码已对 `os.rename` 做兼容并支持有限重试。若仍失败，通常是旧进程（PyCharm / 上次后端的 Python 进程）仍占用 `.db` 目录，关闭后重试。

### 7.5 CUDA 显存不足
调小 `EMBED_BATCH_SIZE`、`INSERT_BATCH_SIZE`（`backend/main.py` 顶部常量），或改用 CPU（会自动回退）。

### 7.6 中文乱码
代码对 CSV 依次尝试 `utf-8-sig / utf-8 / gb18030 / gbk`。新增数据建议统一为 UTF-8。

### 7.7 `pymilvus 未安装`
```bash
pip install "pymilvus>=2.4,<3.0"
```
本地文件模式可能需要 `milvus-lite`，请参考 pymilvus 官方文档。

## 8. 提交约定

提交前确认以下内容**不在**暂存区：

- `.env`、任何密钥文件
- `db/`、`medical_QA_data/`、`models/`
- `node_modules/`、`dist/`、`__pycache__/`
- 本地审计/测试/发布报告

可用以下命令自查：

```bash
git status --short
git ls-files | grep -E "\.env$|\.csv$|\.parquet$|\.safetensors$" && echo "发现不应提交的文件！"
```
