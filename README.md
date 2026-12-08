# MedRAG · 医疗智能问答系统

> 基于 **RAG（检索增强生成）** 的医疗问答系统：先由 LLM 判断问题所属科室，再路由到对应科室的本地向量库检索，经过**去重 + 交叉编码器重排**后，把高质量上下文交给大模型，并在生成后做**安全与一致性检查**。

<p>
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10--3.12-3776AB?logo=python&logoColor=white">
  <img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-0.110+-009688?logo=fastapi&logoColor=white">
  <img alt="Vue" src="https://img.shields.io/badge/Vue-3.5-42B883?logo=vue.js&logoColor=white">
  <img alt="Milvus" src="https://img.shields.io/badge/Milvus-Lite-00A1EA">
  <img alt="License" src="https://img.shields.io/badge/License-MIT-green">
</p>

> ⚠️ **免责声明**：本项目仅用于技术学习与求职展示，**不是医疗诊断工具**，输出内容不能替代执业医师的诊断与治疗建议。如有健康问题请及时就医。

---

## 目录

- [1. 项目简介](#1-项目简介)
- [2. 项目背景与解决的问题](#2-项目背景与解决的问题)
- [3. 核心功能](#3-核心功能)
- [4. 技术栈](#4-技术栈)
- [5. 系统架构](#5-系统架构)
- [6. 核心 RAG 工作流程](#6-核心-rag-工作流程)
- [7. 项目目录结构](#7-项目目录结构)
- [8. 环境要求](#8-环境要求)
- [9. 安装方法](#9-安装方法)
- [10. 配置方法](#10-配置方法)
- [11. 启动方法](#11-启动方法)
- [12. API 接口说明](#12-api-接口说明)
- [13. 关键技术实现](#13-关键技术实现)
- [14. 医疗安全与局限性](#14-医疗安全与局限性)
- [15. 测试方式](#15-测试方式)
- [16. 已知问题](#16-已知问题)
- [17. 后续改进方向](#17-后续改进方向)
- [18. License 与数据准备](#18-license-与数据准备)

> 延伸文档：[架构说明](docs/ARCHITECTURE.md) · [API 说明](docs/API.md) · [开发指南](docs/DEVELOPMENT.md) · [数据集说明](docs/DATASET.md) · [安全说明](docs/SECURITY.md)

---

## 1. 项目简介

MedRAG 是一个**单机可运行**的医疗问答 RAG 系统，包含三个部分：

| 模块 | 技术 | 职责 |
|---|---|---|
| 后端 | Python + FastAPI | 意图识别、科室路由、向量检索、重排、LLM 生成、后处理 |
| 向量库 | Milvus Lite（本地文件） | 按 7 个科室分库存放问答向量，支持离线重建 |
| 前端 | Vue 3 + Vite | 单页问答界面，展示回答、检索片段与分环节耗时 |

核心链路：**问题 → LLM 分诊科室 → 对应科室向量库检索 → 余弦去重 → CrossEncoder 重排 → 约束 Prompt → 流式生成 → 安全/一致性检查 → 返回**。

---

## 2. 项目背景与解决的问题

医疗问答直接让大模型回答，容易出现两个问题：

1. **幻觉**：模型可能编造药物剂量、诊疗建议，风险高；
2. **缺乏依据**：回答无法追溯来源，用户难以判断可信度。

RAG 的思路是"先检索、再生成"：从可信的问答语料中检索最相关的片段，要求模型**只基于检索到的内容作答**，并在检索结果不足时明确拒答。

医疗问题的另一个特点是**科室差异极大**——内科、外科、妇产科、儿科、男科、肿瘤科的问题分布和表述差异明显。因此本项目没有把所有数据混在一个库里，而是**先做科室级路由，再在科室库内检索**，缩小检索空间、提升相关性。

---

## 3. 核心功能

- **科室意图识别与路由**：用 LLM 把用户问题归入 7 个科室之一（内科 / 外科 / 妇产科 / 儿科 / 男科 / 肿瘤科 / 综合），并切换到对应科室库。
- **分科室向量检索**：每个科室一个 Milvus Lite 库，召回 Top-50。
- **余弦相似度去重**：对召回结果按 `id`、`question` 与向量余弦相似度（阈值 0.92）去重，保留 Top-10。
- **CrossEncoder 重排**：用 `BAAI/bge-reranker-base` 对候选做 query-passage 打分并重排。
- **约束式生成**：Prompt 明确要求"只基于文档回答、无关问题直接回复'文档中不存在'"。
- **流式生成（服务端）**：LLM 通过 `stream_complete` 逐段返回，服务端拼接成完整答案后一次性返回 JSON。**接口层未提供 SSE / 打字机流式响应**，前端拿到的是完整结果。
- **生成后处理**：基础安全黑名单 + 答案/上下文一致性检查（字符 bigram 重叠，**启发式，仅衡量用词重合，不做事实核验**）。
- **分环节耗时统计**：intent / route / search / dedup / rerank / postprocess 各阶段耗时随响应返回，前端可视化。
- **索引重建接口**：支持从原始 CSV 重新构建全部科室库（流式向量化 + 分批写入 + 显存回收）。

---

## 4. 技术栈

| 类别 | 选型 | 说明 |
|---|---|---|
| 语言 | Python 3.10 ~ 3.12 | 原始开发环境为 3.12 |
| Web 框架 | FastAPI + Uvicorn | 提供 `/api/ask`、`/api/rebuild-index` |
| 数据校验 | Pydantic | 请求体 `AskRequest` |
| 嵌入模型 | **BGE-M3**（1024 维） | 通过 `llama-index-embeddings-huggingface` 加载，GPU 优先 |
| 向量数据库 | **Milvus Lite**（pymilvus 本地文件模式） | 7 个科室分库，COSINE 度量 |
| 重排序 | **BAAI/bge-reranker-base**（CrossEncoder） | sentence-transformers 加载 |
| 大模型 | **阿里云 DashScope / 通义千问 Qwen-Plus** | 通过 `llama-index-llms-dashscope` 调用 |
| 数据处理 | pandas / numpy | CSV 读取、清洗、向量运算 |
| 前端 | Vue 3 + Vite | 单页应用，`/api` 代理到后端 |

> 说明：本项目**未使用** LangChain / LangGraph，意图识别与路由为自研的轻量编排；也**未使用** Flask（早期前端注释有误，已在 `frontend/src/api.js` 修正）。

---

## 5. 系统架构

```mermaid
flowchart TB
    subgraph Client["客户端"]
        U[用户浏览器] --> V["Vue 3 前端<br/>Vite :5173"]
    end

    V -->|"POST /api/ask"| A["FastAPI 后端<br/>:8080"]

    A --> I["意图识别<br/>Qwen-Plus 分诊 Prompt"]
    I --> R{"科室路由<br/>route_query"}
    R -->|"命中科室"| M[("Milvus Lite<br/>7 个科室库")]
    R -->|"未命中/无关"| X["拒答提示"]

    M --> D["余弦相似度去重<br/>keep Top-10"]
    D --> RR["CrossEncoder 重排<br/>bge-reranker-base"]
    RR --> C["上下文拼接<br/>max 1000 字"]
    C --> P["约束式 Prompt"]
    P --> L["DashScope LLM<br/>stream_complete"]
    L --> PP["安全 + 一致性后处理"]
    PP --> A
    A --> V
```

离线建库流程：

```mermaid
flowchart LR
    CSV["7 个 CSV<br/>约 122 万行"] --> CLEAN["pandas 清洗<br/>编码兼容 / 去空"]
    CLEAN --> EMB["BGE-M3 向量化<br/>仅 question, 1024 维"]
    EMB --> INS["分批写入<br/>每 2000 条 + 显存回收"]
    INS --> DB[("Milvus Lite<br/>按科室分库")]
```

---

## 6. 核心 RAG 工作流程

```mermaid
sequenceDiagram
    autonumber
    participant U as 用户
    participant F as FastAPI
    participant L as LLM (Qwen-Plus)
    participant M as Milvus Lite
    participant R as Reranker

    U->>F: POST /api/ask {question}
    F->>L: 意图识别 Prompt
    L-->>F: 科室名
    F->>F: route_query 校验科室库是否存在
    F->>F: BGE-M3 编码 question
    F->>M: search top_k=50
    M-->>F: 候选片段（含向量）
    F->>F: 余弦去重 → keep 10
    F->>R: predict([question, text]) 重排
    R-->>F: 重排结果
    F->>F: 拼接上下文（max_chars=1000）
    F->>L: 约束 Prompt + 上下文
    L-->>F: 增量片段（服务端拼接）
    F->>F: 安全检查 + 一致性检查
    F-->>U: answer / source / department / timings
```

各环节对应的代码位置：

| 环节 | 函数 | 文件 |
|---|---|---|
| 意图识别 | `recognize_intent` | `backend/main.py` |
| 科室路由 | `route_query` | `backend/main.py` |
| 向量检索 | `search_medical` → `milvus` | `backend/main.py` |
| 去重 | `deduplicate_hits` | `backend/main.py` |
| 重排 | `rerank_hits` | `backend/main.py` |
| 上下文拼接 | `build_context_from_hits` | `backend/main.py` |
| 生成 | `get_answer` | `backend/main.py` |
| 后处理 | `check_safety` / `check_hallucination` / `postprocess_answer` | `backend/main.py` |
| 建库 | `index_medical_to_milvus` | `backend/main.py` |

> 注：`check_hallucination` 是**历史命名**，实际实现为字符 bigram 重叠的启发式文本一致性检查，**不具备医学事实核验能力**（详见 [13.5](#135-生成约束与后处理)）。

---

## 7. 项目目录结构

```text
medical/
├── backend/
│   ├── api.py              # FastAPI 接口层
│   ├── main.py             # 核心 RAG 流水线（意图识别/检索/去重/重排/生成/后处理）
│   └── milvus.py           # Milvus Lite 客户端封装（含 Windows 文件锁兼容）
├── frontend/
│   ├── src/
│   │   ├── App.vue         # 单页问答界面
│   │   ├── api.js          # 请求封装
│   │   ├── main.js
│   │   └── style.css
│   ├── index.html
│   ├── package.json
│   └── vite.config.js      # /api → 127.0.0.1:8080 代理
├── docs/                   # 架构 / API / 开发 / 数据集 / 安全文档
├── tests/                  # 单元测试与 Mock 编排测试
├── config.py               # 配置（路径支持环境变量覆盖）
├── util.py                 # 模型 / LLM 工厂（延迟导入重依赖）
├── download.py             # 模型下载脚本
├── diag_search.py          # 向量库诊断脚本（开发辅助）
├── requirements.txt
├── .env.example
└── .gitignore
```

> `db/`（向量库）、`medical_QA_data/`（原始数据）、`models/`（模型权重）、`node_modules/` 均被 `.gitignore` 排除，不随仓库分发。

---

## 8. 环境要求

- Python **3.10 ~ 3.12**（推荐 3.12）
- Node.js **18+**（前端构建，本项目在 Node 22 下验证）
- 内存建议 **8GB+**（加载 BGE-M3 与 Reranker 需要）
- 可选：NVIDIA GPU（有 CUDA 时自动使用 GPU，否则回退 CPU）

---

## 9. 安装方法

```bash
# 1) 克隆仓库
git clone <your-repo-url>
cd medical

# 2) 安装 Python 依赖（建议先建虚拟环境）
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

# 3) 准备模型（二选一）
#   方式 A：使用脚本从 ModelScope 下载
python download.py
#     下载到 ./models/bge-m3 与 ./models/bge-reranker-base，与 config.py 默认路径一致；
#     若实际落盘目录不同，脚本会打印需要设置的 EMBED_MODEL_PATH / RERANKER_PATH。
#   方式 B：手动放置，目录结构为
#     ./models/bge-m3/            (config.json, pytorch_model.bin, tokenizer...)
#     ./models/bge-reranker-base/ (config.json, model.safetensors...)

# 4) 安装前端依赖（仓库统一使用 npm，锁文件为 package-lock.json）
cd frontend
npm install
cd ..
```

---

## 10. 配置方法

复制环境变量模板并填写：

```bash
cp .env.example .env
```

`.env` 关键项：

| 变量 | 必填 | 说明 |
|---|---|---|
| `DASHSCOPE_API_KEY` | ✅ | 阿里云 DashScope API Key |
| `EMBED_MODEL_PATH` | 否 | BGE-M3 目录，默认 `./models/bge-m3` |
| `RERANKER_PATH` | 否 | Reranker 目录，默认 `./models/bge-reranker-base` |
| `DB_PATH` | 否 | 向量库根目录，默认 `./db` |
| `DATA_DIR` | 否 | 原始数据目录，默认 `./medical_QA_data` |

> `.env` 已被 `.gitignore` 忽略，**切勿提交真实密钥**。

---

## 11. 启动方法

```bash
# 1) 启动后端（项目根目录）
python backend/api.py
# 或：python -m backend.api
# 或：uvicorn backend.api:app --host 127.0.0.1 --port 8080

# 2) 启动前端（另开终端）
cd frontend
npm run dev
```

打开 `http://127.0.0.1:5173`，输入问题即可。首次使用需先构建索引：

- 点击页面右上角 **「重建索引」**，或
- 调用 `POST /api/rebuild-index`，或
- 直接运行建库：

```bash
python -c "import sys; sys.path.insert(0,'.'); from backend.main import index_medical_to_milvus; print(index_medical_to_milvus())"
```

> 建库需要 `medical_QA_data/` 下的 CSV（不随仓库分发，见 [数据准备](#18-license-与数据准备)）。

---

## 12. API 接口说明

### POST `/api/ask`

请求：

```json
{ "question": "甲状腺癌早期常见症状有哪些？" }
```

响应（节选）：

```json
{
  "answer": "……",
  "source": [
    {
      "rank": 1,
      "source": 0.8231,
      "text": "问题:...\n答案:...",
      "metadata": { "question": "...", "id": 123, "department": "肿瘤科", "db_name": "medical_oncology" }
    }
  ],
  "department": "肿瘤科",
  "route": { "ok": true, "dept": "肿瘤科", "db_name": "medical_oncology", "reason": "路由到正确的科室肿瘤科" },
  "timings": { "intent": 320.1, "route": 0.2, "search": 45.3, "dedup": 1.1, "rerank": 88.4, "postprocess": 0.3, "total": 455.4 }
}
```

- 当未命中科室 / 未检索到内容 / 触发后处理拦截时，`answer` 为提示语，`source` 为**空字符串 `""`**（不是空数组，前端按 falsy 处理）；正常回答时 `source` 为数组。
- 交互式文档：启动后端后访问 `http://127.0.0.1:8080/docs`。

### POST `/api/rebuild-index`

重建全部科室向量库。**无鉴权、会清空并重建**，仅限本地使用。

```json
{ "ok": true, "message": "索引构建完成，写入 milvus 1221343 条数据" }
```

更多细节见 [`docs/API.md`](docs/API.md)。

---

## 13. 关键技术实现

### 13.1 科室级路由，缩小检索空间
`recognize_intent` 用一条强约束 Prompt 让 LLM 只输出科室名；`route_query` 再校验对应库文件是否存在，避免"LLM 输出不存在的科室"导致空检索。相比全库检索，分科室显著降低了跨科室噪声。

### 13.2 两阶段筛选：召回 → 去重 → 重排
- **召回**：向量检索 Top-50，保证覆盖率；
- **去重**：先按 `id`/`question` 精确去重，再用向量余弦相似度（0.92 阈值）剔除近重复，压到 Top-10；
- **重排**：CrossEncoder 对 `(question, text)` 逐对打分，按相关性降序。

去重放在重排之前，是为了避免重排模型被大量重复片段"占满"候选名额。

### 13.3 流式建库，控制显存峰值
`vectorize_and_insert_stream` 每处理 3200 条就向量化并每 2000 条写入一次，随后 `del` + `gc.collect()` + `torch.cuda.empty_cache()`。相比"全量向量化后一次性写入"，显著降低峰值内存，避免百万级数据建库时进程崩溃。

### 13.4 Windows 下的 Milvus 文件锁兼容
Milvus Lite 在 Windows 上重建库时会遇到 `WinError 183`（文件已存在）导致 `os.rename` 失败。`backend/milvus.py` 对 `os.rename` 做了兼容包装（冲突时改用 `os.replace`），并在 `insert` 中对该类错误做有限重试。

### 13.5 生成约束与后处理
- Prompt 明确"只基于文档回答"，形成**提示词层面**的约束（不是强制校验）；
- `check_safety` 做基础敏感短语黑名单匹配；
- `check_hallucination` 计算**答案与上下文的字符 bigram 重叠率**（阈值 0.15），低于阈值视为"答案与检索内容偏离"。

> **关于命名与能力边界**：该函数名沿用自早期版本（历史命名），其真实含义是**启发式文本一致性检查**——只衡量"答案用词是否出现在上下文中"，**既不判断语义，也不验证任何医学事实**。答案可能与上下文用词高度重叠但结论错误，也可能用词不同却完全正确。它不是幻觉检测器，不能作为医疗正确性的依据；上下文缺失时会直接判定不通过。
>
> 这两项都只是**基础防护**，不等价于医疗合规审核或事实核验，详见[局限性](#14-医疗安全与局限性)。

### 13.6 可观测性
每个环节用 `time.perf_counter()` 计时，`_finsh_timings` 汇总后随 API 返回，前端以进度条形式展示，便于定位性能瓶颈。

---

## 14. 医疗安全与局限性

**必须明确：本项目不是医疗诊断工具。**

- 回答仅基于检索到的问答语料，语料本身可能存在错误或过时信息；
- `check_hallucination` 实质是**字符重叠启发式文本一致性检查**，只能发现"答案与检索内容几乎不重合"，**无法验证医学事实是否正确**，也无法识别"用词重合但结论错误"；
- `check_safety` 仅覆盖极少数敏感短语，**不构成内容合规审核**；
- 系统为**单轮问答**，不维护对话上下文，不理解追问；
- 未接入患者个人信息，不处理真实病历。

**使用边界**：仅用于技术演示与学习；任何真实健康问题请咨询执业医师。

---

## 15. 测试方式

```bash
# 运行单元测试（不依赖真实模型 / 网络 / 向量库）
python -m unittest discover -s tests -v
```

测试覆盖：
- CSV 解析与清洗（含表头、空值、编码分支）；
- 上下文拼接（长度截断、空结果）；
- 去重（id/question/向量余弦）；
- 安全检查与一致性检查；
- `query_medical` 编排（Mock LLM 与检索）。

> 真实 Milvus 检索、BGE-M3 嵌入、Reranker、DashScope 调用需要模型文件与 API Key，未纳入自动化测试（相关验证记录保留在本地，不随仓库分发）。

---

## 16. 已知问题

1. **无文本切分（Chunking）**：整条 `问题+答案` 作为一个检索单元，长答案在拼接时会被 `max_chars=1000` 截断。
2. **仅对 question 做向量化**：入库向量来自问题，但重排与上下文使用"问题+答案"，二者语义单元不完全一致。
3. **一致性检查为基础启发式**：bigram 重叠无法识别"语义相关但事实错误"的回答。
4. **意图识别缺少兜底**：LLM 若输出不规范科室名，会走到"科室库不存在"分支。
5. **`/api/rebuild-index` 无鉴权**，且 `CORS` 全开，仅适合本地/内网。
6. **依赖版本未在干净环境逐包验证**（见 `requirements.txt` 说明）。
7. **`source` 字段类型不统一**：拒答/拦截时返回空字符串 `""`，正常回答时返回数组，接口契约不够严谨（前端按 falsy 兼容）。
8. **流式输出未透传到前端**：后端在服务端拼接完整答案后才返回，页面没有逐字输出效果。

---

## 17. 后续改进方向

- **切分与元数据**：按段落/长度切分答案，补充科室、疾病、来源等元数据，支持过滤检索。
- **混合检索**：向量 + BM25 关键词召回融合，提升专有名词命中率。
- **Query 改写 / 多轮**：结合对话历史做指代消解与改写。
- **更强的 Grounding 校验**：用 NLI 模型或引用对齐，替代字符重叠。
- **评测体系**：构建小规模评测集，统计 Recall@K、MRR、答案可用率。
- **工程化**：接口鉴权、限流、结构化日志、Docker Compose 一键启动。
- **前端体验**：流式打字机效果、引用高亮、错误态与空态优化。

---

## 18. License 与数据准备

### 代码许可
本项目代码采用 **MIT License**，详见 [`LICENSE`](LICENSE)。

### 数据集与数据准备

本项目使用 7 个医学科室的问答数据构建向量知识库，涵盖内科、外科、妇产科、儿科、男科、肿瘤科及综合问答，共计**约 122 万条**问答记录。

数据采用 CSV 格式存储，包含 `question` 和 `answer` 两个字段（UTF-8、无表头）。系统通过分批读取、文本向量化和批量写入的方式完成知识库构建，并按照医学科室分别建立向量索引：先由 BGE-M3 生成 1024 维向量，再写入 Milvus Lite 的 7 个科室库（COSINE 相似度）。详细流程见 [`docs/DATASET.md`](docs/DATASET.md) 与 [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)。

**数据准备：**

本仓库提供完整的数据处理与索引构建代码，**不包含原始数据文件及预构建的向量数据库**。运行项目前，需要自行准备符合上述字段结构的 CSV 数据，并按照项目配置放置到对应目录（默认 `medical_QA_data/`）；文件名与科室的映射关系见 `backend/main.py` 的 `FILENAME_TO_DEPT`。

### 模型许可
- BGE-M3、bge-reranker-base 为 BAAI 开源模型，使用请遵循其各自许可证。
- 通义千问（DashScope）为阿里云商业服务，需自行申请 Key 并遵守服务条款。

---

<p align="center"><i>如果这个项目对你有帮助，欢迎 Star ⭐</i></p>
