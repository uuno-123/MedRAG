# 架构说明（ARCHITECTURE）

本文描述 MedRAG 的实际分层、模块职责、数据流与关键设计决策。所有内容与仓库代码一致。

## 1. 分层

```
┌──────────────────────────────────────────────┐
│  表现层   Vue 3 + Vite（frontend/src）        │
├──────────────────────────────────────────────┤
│  接口层   FastAPI（backend/api.py）            │
├──────────────────────────────────────────────┤
│  编排层   RAG 流水线（backend/main.py）        │
├──────────────────────────────────────────────┤
│  存储层   Milvus Lite 封装（backend/milvus.py）│
├──────────────────────────────────────────────┤
│  模型层   BGE-M3 / bge-reranker / DashScope    │
│           （util.py 工厂 + 延迟导入）          │
└──────────────────────────────────────────────┘
```

## 2. 模块职责

| 文件 | 职责 | 关键内容 |
|---|---|---|
| `backend/api.py` | HTTP 接口 | `/api/ask`、`/api/rebuild-index`；启动前注入 `sys.path`；`uvicorn.run(app=app)` |
| `backend/main.py` | 核心编排 | 数据加载、向量化、建库、意图识别、路由、检索、去重、重排、生成、后处理 |
| `backend/milvus.py` | 向量库封装 | 单例 `MilvusClient`、切库、插入重试、Windows `os.rename` 兼容 |
| `config.py` | 配置中心 | 路径与 Key，全部支持环境变量覆盖 |
| `util.py` | 模型工厂 | `get_embed_model` / `get_dashscope_llm`，重依赖延迟导入 |
| `download.py` | 模型下载 | 通过 ModelScope 下载到 `./models` |
| `diag_search.py` | 诊断脚本 | 检查库、字段、索引、抽样检索 |
| `frontend/src/App.vue` | 单页交互 | 提问、重建索引、耗时展示、片段列表 |
| `frontend/src/api.js` | 请求封装 | `fetch` POST 封装，统一错误处理 |

## 3. 数据流

### 3.1 离线建库

1. `load_medical_qa_by_dept(data_dir)`：遍历 `*.csv`，按文件名映射科室（`FILENAME_TO_DEPT`），依次尝试 `utf-8-sig / utf-8 / gb18030 / gbk` 读取，`fillna("")`，跳过空 `question`。
2. `index_medical_to_milvus()`：加 `_db_lock`，逐科室：
   - `init_medical_db(dept)`：切库、删除旧 collection、`create_collection(dimension=1024, metric_type="COSINE")`；
   - `vectorize_and_insert_stream(qa_list)`：每 3200 条向量化（仅 `question`），每 2000 条写入，随后释放内存与显存；
   - `_release_collection_only()`：释放 collection。
3. 数据行结构：

```python
{
    "id": int,
    "vector": [float] * 1024,
    "text": "问题:...\n答案:...",
    "question": str,
    "answer": str,
    "department": str,
}
```

### 3.2 在线查询

1. `recognize_intent(question)` → 科室名（LLM）。
2. `route_query(dept)` → 校验库文件存在，返回路由信息。
3. `connect_db(dept)` → 切换并 `load_collection`（带 `_loaded_dept` 缓存，避免重复 load）。
4. `client.search(top_k=50, output_fields=[... "vector"])`。
5. `deduplicate_hits`：`id`/`question` 精确去重 → 余弦相似度 0.92 阈值去重 → `keep_k=10`。
6. `rerank_hits`：CrossEncoder 打分重排。
7. `build_context_from_hits`：过滤 `distance < 0.5`（COSINE 相似度），拼接至 `max_chars=1000`。
8. `get_answer`：`stream_complete` 逐段输出，服务端拼接为完整字符串（接口层一次性返回，无 SSE）。
9. `postprocess_answer`：安全黑名单 + 字符 bigram 重叠的**启发式**一致性检查（不验证医学事实）。
10. 返回 `answer / source / department / route / timings`。

## 4. 关键设计决策与权衡

### 4.1 为什么按科室分库
7 个科室的问题分布差异大。全库检索会引入大量跨科室噪声，且单库数据量大、检索慢。分库后每个库更小、更聚焦；代价是必须先做路由，路由错误会直接导致检索失败。

### 4.2 为什么去重置于重排之前
召回 50 条中常有大量近重复（同义问法）。若先重排，重复片段会挤占 Top-10 名额。先去重再重排，能让重排模型在更"多样"的候选上工作。

### 4.3 为什么只对 question 向量化
医疗问答的答案往往较长且口语化，直接用答案向量会稀释语义。用"标准问题"作为检索键，更接近用户提问的分布。代价是检索单元与生成上下文（问题+答案）不完全一致。

### 4.4 为什么流式建库
百万级数据一次性向量化会产生巨大的中间列表（`vectors`），在 8GB 内存机器上易 OOM。流式处理把峰值控制在单个 chunk 规模。

### 4.5 全局状态与并发
- `milvus.client` 为进程级单例；
- `_gpu_embed_model`、`_reranker` 为懒加载单例；
- `_loaded_dept` 记录当前已加载科室，避免重复 `load_collection`；
- `query_medical` 与 `index_medical_to_milvus` 均持有 `_db_lock`，**串行化**对 Milvus 的访问，避免切库竞态。代价是并发吞吐受限（单机场景可接受）。

## 5. 错误处理

| 场景 | 行为 |
|---|---|
| 无 CSV | `FileNotFoundError` |
| 编码均失败 | 回退默认编码读取 |
| 向量数与问答数不一致 | `ValueError` |
| 路由失败（科室为空/库不存在） | 返回固定提示，`source=[]` |
| 检索为空 | 返回固定提示 |
| LLM / 向量库异常 | 接口层捕获，返回 HTTP 500 |
| pymilvus 未安装 | `RuntimeError`，提示安装 |

## 6. 扩展点

- 新增科室：在 `FILENAME_TO_DEPT`、`DEPT_TO_DB_SLUG` 增加映射，放入对应 CSV，重建索引。
- 替换 LLM：修改 `util.get_dashscope_llm`。
- 替换嵌入/重排：修改 `_get_gpu_embed_model` / `_get_reranker` 及 `config` 路径。
- 增加检索阶段：在 `search_medical` 中插入（如混合检索）。
