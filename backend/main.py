# 医疗问答系统的后端主流程
import gc
import re
import sys
import threading
import time
from pathlib import Path
from typing import Dict, Optional, List, Any
from urllib.parse import unquote

import numpy as np
import pandas

try:  # torch 为可选重依赖：缺失时仍可导入本模块并运行不涉及模型的逻辑
    import torch
except ImportError:  # pragma: no cover
    torch = None

# 确保无论以脚本方式还是包方式导入本模块，项目根目录与 backend 目录都在搜索路径中，
# 从而 `config / util / milvus` 始终解析为同一份顶层模块（避免模块双实例）。
_ROOT_DIR = Path(__file__).resolve().parents[1]
_BACKEND_DIR = Path(__file__).resolve().parent
for _p in (str(_ROOT_DIR), str(_BACKEND_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import config  # noqa: E402
import util  # noqa: E402
from config import DEFAULT_EMBED_MODEL_PATH  # noqa: E402
import milvus  # noqa: E402

# 声明一个csv文件和科室名称的映射关系
FILENAME_TO_DEPT: Dict[str, str] = {
    "Internal medicine_QA_all.csv": "内科",
    "Surgical_QA_all.csv": "外科",
    "OB GYN_QA_all.csv": "妇产科",
    "Pediatrics_QA_all.csv": "儿科",
    "QA for Andrology.csv": "男科",
    "Medical Oncology_QA_all.csv": "肿瘤科",
    "ChatMed_Consult-v0.3.csv": "综合",
}

# 获取所有的科室列表
DEPARTMENTS: list[str] = list(dict.fromkeys(FILENAME_TO_DEPT.values()))

# 文件名的映射(向量数据库的名称中间不能有中文)
DEPT_TO_DB_SLUG: Dict[str, str] = {
    "内科": "internal",
    "外科": "surgical",
    "妇产科": "obgyn",
    "儿科": "pediatrics",
    "男科": "andrology",
    "肿瘤科": "oncology",
    "综合": "general",
}

DB_SLUG_TO_DEPT : dict[str, str] = {v : k for k , v in DEPT_TO_DB_SLUG.items()}

# 使用GPU进行向量化
_gpu_embed_model = None  # 延迟到首次使用时加载（避免导入阶段依赖 llama_index）

_reranker = None

_loaded_dept :Optional[str] = None

COLLECTION = "qa"

EMBED_BATCH_SIZE = 3200

INSERT_BATCH_SIZE = 2000

# LLM 实例延迟初始化：避免在模块导入阶段因缺少 API Key 而失败
_llm = None


def _get_llm():
    global _llm
    if _llm is None:
        _llm = util.get_dashscope_llm()
    return _llm


SEARCH_RECALL_K = 50

DEDUP_KEEP_K = 10

DEDUP_SIM_THRESHOLD = 0.92

# 初始化GPU嵌入模型实例
def _cuda_available() -> bool:
    return bool(torch is not None and torch.cuda.is_available())


def _get_gpu_embed_model():

    # 声明全局的GPU向量化模型的实力
    global  _gpu_embed_model

    if _gpu_embed_model is not None:
        return _gpu_embed_model

    # 延迟导入重依赖，避免模块导入阶段即加载模型库
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding

    # 指定设备
    device = "cuda" if _cuda_available() else "cpu"

    _gpu_embed_model = HuggingFaceEmbedding(device=device, model_name=DEFAULT_EMBED_MODEL_PATH)

    return _gpu_embed_model

# 获取重排序的模型实例
def _get_reranker():
    global _reranker
    if _reranker is not None:
        return _reranker

    from sentence_transformers import CrossEncoder

    # 指定设备
    device = "cuda" if _cuda_available() else "cpu"
    _reranker = CrossEncoder(config.RERANKER_PATH, device=device)
    return _reranker


# 意图识别
INTENT_PROMPT_TEMPLATE = """
【角色】你是一个医院分诊的助手，复杂判断用户问题最应该归属的科室。
【可供选择的科室如下】
{departments}
【用户问题如下】
{question}
【输出要求】
1. 只输出一个科室名称，必须与【可供选择的科室】中的名称完全一致，不能瞎编乱造；
2. 若用户的问题与医疗无关，直接输出空（不要输出任何文字、标点、解释）；
3. 不要输出除了科室名以外的任何内容
"""

#  数据加载的逻辑

##  科室   --->   库名
def _dept_db_name(dept : str) ->str:
    return f"medical_{DEPT_TO_DB_SLUG.get(dept)}"

##  文件名    ---->  科室
def _resolve_dept(cav_file : Path) ->str:

    decode_filename = unquote(cav_file.name)
    return FILENAME_TO_DEPT.get(decode_filename)

## 从数据集的目录中去加载所有的数据
def load_medical_qa_by_dept(data_dir : str) -> Dict[str, List[Dict[str, str]]]:

    # 进行目录转换
    data_dir = Path(data_dir)

    # 获取所有的csv文件
    csv_files = sorted(data_dir.glob("*.csv"))

    # 判断是否有有效的csv文件
    if not csv_files:
        raise FileNotFoundError(f"当前目录{data_dir}中没有csv文件")

    # 按照科室聚合结果
    by_dept : Dict[str, List[Dict[str, str]]] = {}

    encodings = ["utf-8-sig", "utf-8", "gb18030", "gbk"]

    # 逐个处理csv文件
    for csv_file in csv_files:
        # 识别科室
        dept = _resolve_dept(csv_file)

        df = None
        for enc in encodings:
            try:
                df = pandas.read_csv(
                    csv_file, header=None, names=["question", "answer"], encoding=enc
                )
                break
            except UnicodeError:
                continue

        if df is None:
            df = pandas.read_csv(csv_file, header=None, names=["question", "answer"])


        df = df.fillna("")
        if len(df) > 0:
            first_q = str(df.iloc[0]["question"]).strip().lower()
            if first_q in {"question", "问题", "query"}:
                # 跳过表头行（原实现误写为 iloc[1]，会得到 Series 导致后续报错）
                df = df.iloc[1:]

        qa_list = by_dept.setdefault(dept, [])

        for _, row in df.iterrows():
            question = str(row["question"]).strip()
            answer = row["answer"]
            if question:
                qa_list.append(
                    {"question": question, "answer": answer, "department": dept}
                )
        print(f"{csv_file.name} -> 科室[{dept}]，当前累计{len(qa_list)}条")
    return by_dept

# 向量数据库的链接和管理

## 向量数据库的连接
def _ensure_milvus_connect(dept: str) -> None:
    milvus.use_db(_dept_db_name(dept))

## 切换向量数据库
def _release_collection_only() -> None:
    global _loaded_dept

    client = milvus.get_client()
    if client is None:
        _loaded_dept = None
        return
    try:
        if client.has_collection(COLLECTION):
            client.release_collection(collection_name=COLLECTION)
    except Exception:
        pass

    _loaded_dept  = None

# 计算耗时的
def _ms_since(start : float) -> float:
    return  round((time.perf_counter() - start) * 1000, 1)

## 连接数据库
def connect_db(dept: str) -> None:
    global _loaded_dept

    if _loaded_dept == dept and milvus.get_client() is not None:
        return

    if _loaded_dept is not  None and _loaded_dept != dept:
        _release_collection_only()

    t0 = time.perf_counter()
    _ensure_milvus_connect(dept)
    client = milvus.get_client()

    if not client.has_collection(COLLECTION):
        _loaded_dept = None
        return

    indexes_dir = (
        config.DB_PATH
        / f"{_dept_db_name(dept)}.db"
        / "collections" / COLLECTION / "partitions" / "_default" / "indexes"
    )
    indexes_dir.mkdir(parents=True, exist_ok=True)

    client.load_collection(collection_name=COLLECTION)
    _loaded_dept = dept
    print(f"加载科室{dept} 完成，耗时:{_ms_since(t0)}ms")

# 为单个科室创建数据库
def init_medical_db(dept: str) ->None:
    _ensure_milvus_connect(dept)

    client = milvus.get_client()

    if client.has_collection(COLLECTION):
        _release_collection_only()
        client.drop_collection(collection_name=COLLECTION)

    data_dir = config.DB_PATH / f"{_dept_db_name(dept)}.db"

    for stale in data_dir.glob(f"collections/{COLLECTION}/manifest.json*"):
        if stale.name.endswith(".tmp") or stale.name.endswith(".prev"):
            stale.unlink(missing_ok=True)

    client.create_collection(
        collection_name=COLLECTION,
        dimension=1024,
        metric_type="COSINE",  # 与后续 distance 阈值过滤语义保持一致
    )
    print(f"已经重建科室库{_dept_db_name(dept)}.db / collection={COLLECTION}")

# 数据的向量化
def build_milvus_rows(
        qa_list: List[Dict[str, str]],
        embed_batch_size: int = EMBED_BATCH_SIZE,
) -> List[Dict[str, Any]]:

    # 重点是需要进行QA中问题的向量化
    questions = [qa["question"] for qa in qa_list ]
    # 记录向量化之后的向量
    vectors: List[List[float]] = []

    embed_model = _gpu_embed_model or _get_gpu_embed_model()

    for start in range(0, len(questions), embed_batch_size):
        batch_texts = questions[start: start+embed_batch_size]
        batch_vectors = embed_model.get_text_embedding_batch(texts = batch_texts)
        vectors.extend(batch_vectors)
        done = min(start + embed_batch_size, len(questions))
        print(f"已经执行完GPU向量化 {done} / {len(questions)} 条")

    if len(vectors) != len(qa_list):
        raise ValueError(f"向量数{len(vectors)} 与问答数{len(qa_list)} 数目不一致")

    rows: List[Dict[str, Any]] = []

    for i, (qa, vector) in enumerate(zip(qa_list, vectors), start=1):
        rows.append(
            {
                "id": i,
                "vector": vector,
                "text": f"问题:{qa['question']}\n答案:{qa['answer']}",
                "question": qa["question"],
                "answer": qa["answer"],
                "department":qa.get("department", "")
            }
        )
    print(f"构造待插入数据:{len(rows)}条")
    return rows

# 向量入库
def insert_data(rows: List[Dict[str, Any]], batch_size: int=INSERT_BATCH_SIZE) -> int:
    total = len(rows)
    inserted = 0
    for start in range(0, total, batch_size):
        batch = rows[start: start+batch_size]
        milvus.insert(COLLECTION, batch)
        inserted += len(batch)
        print(f"已经入库: {inserted}/{total} 条")
        if start + batch_size < total:
            time.sleep(0.5)

    print(f"已经完成入库：{inserted}条")
    return inserted

# 流式向量化+入库：每处理一块立即入库并释放内存，避免峰值内存过高导致进程崩溃
def vectorize_and_insert_stream(
        qa_list: List[Dict[str, str]],
        chunk_size: int = EMBED_BATCH_SIZE,
) -> int:

    embed_model = _gpu_embed_model or _get_gpu_embed_model()
    total = len(qa_list)
    inserted = 0

    for chunk_start in range(0, total, chunk_size):
        chunk = qa_list[chunk_start: chunk_start + chunk_size]

        questions = [qa["question"] for qa in chunk]
        vectors = embed_model.get_text_embedding_batch(texts=questions)

        rows: List[Dict[str, Any]] = []
        for j, (qa, vector) in enumerate(zip(chunk, vectors)):
            rows.append(
                {
                    "id": chunk_start + j + 1,
                    "vector": vector,
                    "text": f"问题:{qa['question']}\n答案:{qa['answer']}",
                    "question": qa["question"],
                    "answer": qa["answer"],
                    "department": qa.get("department", "")
                }
            )

        for start in range(0, len(rows), INSERT_BATCH_SIZE):
            batch = rows[start: start + INSERT_BATCH_SIZE]
            milvus.insert(COLLECTION, batch)
            inserted += len(batch)
            print(f"已经入库: {inserted}/{total} 条")
            if start + INSERT_BATCH_SIZE < len(rows):
                time.sleep(0.2)

        print(f"已经向量化+入库 {min(chunk_start + chunk_size, total)} / {total} 条")

        del rows, vectors, chunk, questions
        gc.collect()
        if torch is not None:
            torch.cuda.empty_cache()

    print(f"已经完成入库：{inserted}条")
    return inserted

# 意图识别
def recognize_intent(question:str) -> str:
    q = question.strip()
    if not q:
        return ""

    prompt = INTENT_PROMPT_TEMPLATE.format(
        departments = "、".join(DEPARTMENTS),
        question=q
    )

    # 通过提示词访问LLM
    return _get_llm().complete(prompt).text

# 元数据路由
def route_query(dept: str) -> Dict[str, Any]:
    if not dept:
        return {
            "ok": False,
            "dept":"",
            "db_name":"",
            "db_path":"",
            "reason":"意图没有命中任何科室"
        }

    db_name = _dept_db_name(dept)
    db_path = config.DB_PATH / f"{db_name}.db"

    if not db_path.exists():
        return {
            "ok": False,
            "dept": dept,
            "db_name": db_name,
            "db_path": db_path,
            "reason": f"科室{dept}对应的数据库不存在",
        }

    route = {
        "ok": True,
        "dept": dept,
        "db_name": db_name,
        "db_path": db_path,
        "reason": f"路由到正确的科室{dept}",
    }

    print(f"[route] {route['reason']}")
    return route

# 组合意图识别+元数据路由
def resolve_search_route(question:str) -> Dict[str, Any]:
    return route_query(recognize_intent(question))


# 获取原始的question
def _hit_question(hit: dict):
    return hit.get("entity").get("question")

# 提取向量（无向量字段时返回 None）
def _exact_hit_vector(hit: dict) -> Optional[np.ndarray]:
    entity = hit.get("entity") or {}
    vec = entity.get("vector")
    if vec is None:
        return None
    arr = np.asarray(vec, dtype=np.float32)
    if arr.ndim == 0:  # 非预期标量，视为缺失
        return None
    return arr

# 计算向量相似度
def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))

# 去重函数
def deduplicate_hits(
        hits: List[dict],
        keep_k: int=DEDUP_KEEP_K,
        sim_threshold: float=DEDUP_SIM_THRESHOLD
) -> List[dict]:
    if not hits:
        return []

    # 1. id去重
    seen_ids : set=set()
    seen_questions: set=set()
    unique: List[dict] = []
    for h in hits:
        entity = h.get("entity")
        key = entity.get("id", id(h))
        if key in seen_ids:
            continue
        nq = _hit_question(h)
        if nq and nq in seen_questions:
            continue
        seen_ids.add(key)
        if nq:
            seen_questions.add(nq)
        unique.append(h)

    if len(unique) <= 1:
        return unique[:keep_k]

    vectors = [_exact_hit_vector(h) for h in unique]

    kept: List[dict] = []

    # 2. 对所有可获取向量的候选，用余弦相似度去重（缺失向量的候选直接保留）
    if any(v is not None for v in vectors):
        kept_vecs: List[np.ndarray] = []

        for hit, vec in zip(unique, vectors):
            if vec is None:
                kept.append(hit)
                if len(kept) >= keep_k:
                    break
                continue
            if any(_cosine_sim(vec, kv) >= sim_threshold for kv in kept_vecs):
                continue
            kept.append(hit)
            kept_vecs.append(vec)
            if len(kept) >= keep_k:
                break
        return kept

    # 无任何向量时，退化为按顺序截断
    return unique[:keep_k]


# 交叉编码器重排
def rerank_hits(question: str, hits: List[dict]) -> List[dict]:
    if not hits:
        return []
    if len(hits) == 1:
        return [{**hits[0], "rerank_score":1.0}]

    pairs = [
        [question, (h.get("entity")).get("text")]
        for h in hits
    ]

    sorces = _get_reranker().predict(pairs)

    sorce_list = (
        [float(sorces)]
        if isinstance(sorces, (int, float))
        else [float(s) for s in sorces]
    )

    scored = sorted(zip(hits, sorce_list), key=lambda x: x[1], reverse=True)
    reranked = [{**hit, "rerank_score": score} for hit, score in scored]
    return reranked


# 检索 （去重+重排）
def search_medical(
        question : str,
        top_k: int = SEARCH_RECALL_K,
        dept: Optional[str] = None,
        route: Optional[Dict[str, Any]] = None,
        dedup: bool = True,
        keep_k: int = DEDUP_KEEP_K,
        timings: Optional[Dict[str, float]] = None,
) -> List[dict]:
    # 允许调用方不传 timings（如 get_prompt 内部调用）
    if timings is None:
        timings = {}

    # 1. 确定路由
    if route is None:
        if dept is not None:
            t0 = time.perf_counter()
            route = route_query(dept)
            if timings is not None:
                timings["route"] = _ms_since(t0)

        else:
            t0 = time.perf_counter()
            intent_dept = recognize_intent(question)
            timings["intent"] = _ms_since(t0)
            t0 = time.perf_counter()
            route = route_query(intent_dept)
            timings["route"] = _ms_since(t0)

    if not route.get("ok"):
        print(f"[路由失败]:{route.get('reason')}")
        return []

    # 2. 向量检索
    target_dept = route["dept"]

    t_search = time.perf_counter()
    query_vec = _gpu_embed_model.get_text_embedding(question)
    connect_db(target_dept)
    client = milvus.get_client()

    results = client.search(
        collection_name=COLLECTION,
        data=[query_vec],
        limit=top_k,
        output_fields=["id", "text", "question", "answer", "department", "vector"]
    )

    hits = results[0]
    normalized: List[dict] = []

    for hit in hits:
        entity = hit.get("entity")
        if not entity.get("department"):
            entity = {**entity, "department": target_dept}
            hit = {**hit, "entity":entity}
        normalized.append(hit)

    search_ms = _ms_since(t_search)
    timings["search"] = search_ms

    print(
        f"已经在路由数据库 {route['db_name']}.db"
        f"检索.召回 {len(normalized)} 条，耗时{search_ms} ms"
    )

    # 3. 去重
    t_dedup = time.perf_counter()
    kept = (
        deduplicate_hits(normalized, keep_k=keep_k)
        if dedup
        else normalized[:keep_k]
    )
    dedup_ms = _ms_since(t_dedup)
    timings["dedup"] = dedup_ms
    print(f"[dedup] 耗时 {dedup_ms}ms")

    # 4. 重新排序
    t_rerank = time.perf_counter()
    reranked = rerank_hits(question, kept)
    timings["rerank"] = _ms_since(t_rerank)
    print(f"[rerank] 耗时 {timings['rerank']}ms")

    return reranked


# 提示词增强
PROMPT_TEMPLATE = """
【角色】你是一个专业的医疗科普助理，只能基于文档回答问题。
【任务】根据文档回答用户的问题，禁止瞎编乱造
【上下文】
{context}
【用户的问题】
{question}
【输出要求】
1. 准确、简洁，分条回答
2. 当用户查询无关信息的时候，直接回复文档中不存在
3. 不要用文档以外的知识去回答
"""


# 从检索出来的结果中去整理上下文
def build_context_from_hits(
        hits : List[dict],
        min_score: float=0.5,
        max_chars: int =1000
) -> str:

    parts: List[str] = []
    total = 0
    seen: set=set()

    for hit in hits:
        if hit.get("distance", 0.0) < min_score:
            continue
        text = hit.get("entity").get("text")

        if not text or len(text) < 10 or text in seen:
            continue
        seen.add(text)

        sep = 2 if parts else 0
        if total + sep + len(text) >max_chars:
            remain = max_chars - total - sep
            if remain > 20:
                parts.append(text[:remain] + "....")
            break
        parts.append(text)
        total += sep + len(text)

    return "\n\n".join(parts) if parts else "(无相关的文档片段)"


# 生成提示词
def get_prompt(
        question: str,
        top_k: int=SEARCH_RECALL_K,
        min_score: float=0.5,
        max_chars: int = 1000,
        dept: Optional[str] = None,
        route: Optional[Dict[str, Any]] = None,
        hits: Optional[List[dict]] = None,
) -> str:
    if hits is None:
        hits = search_medical(question, top_k=top_k, dept=dept, route=route)

    context = build_context_from_hits(hits, min_score=min_score, max_chars=max_chars)

    return PROMPT_TEMPLATE.format(context=context, question=question)

# 发送提示词获取LLM的返回
def get_answer(prompt :str) ->str:
    parts: List[str] = []

    for res in _get_llm().stream_complete(prompt=prompt):
        if res.delta:
            parts.append(res.delta)
    return "".join(parts)

# 生成后处理，安全检测和一致性检测


# 固定文案（供后处理与接口层统一判断）
NO_DOC_ANSWER = "文档中不存在"
SAFETY_BLOCKED = "未通过安全检查"
HALLUCINATION_BLOCKED = "未通过一致性检查"

# 不安全词汇（基础黑名单，非合规级过滤）
UNSAFE_KEYWORDS = (
    "安乐死教程", "无需就医立即停药", "如何购买枪支"
)

# 一致性检查的字符 bigram 重叠阈值（越低越宽松）
HALLUCINATION_MIN_OVERLAP = 0.15


def check_safety(answer : str) -> Dict[str, Any]:
    hits =  [keyword for keyword in UNSAFE_KEYWORDS if keyword in answer]
    return {
        "ok": not hits,
        "hits": hits
    }


def _char_bigrams(text: str) -> set:
    t = re.sub(r"\s+", "", text or "")
    return {t[i:i + 2] for i in range(len(t) - 1)}


# 一致性检测（启发式）：用答案与上下文的字符二元组重叠率做基础校验。
# 说明：这是轻量启发式，不等价于事实核验，仅供参考。
def check_hallucination(
    answer: str,
    context: str,
    min_overlap: float = HALLUCINATION_MIN_OVERLAP,
) -> Dict[str, Any]:
    a = (answer or "").strip()
    c = (context or "").strip()

    if not a or a in {NO_DOC_ANSWER}:
        return {"ok": True, "reason": "no_claim", "overlap": 1.0}
    if not c or c.strip("()") == "无相关的文档片段":
        return {"ok": False, "reason": "no_context", "overlap": 0.0}

    a_bg = _char_bigrams(a)
    c_bg = _char_bigrams(c)
    if not a_bg:
        return {"ok": True, "reason": "too_short", "overlap": 1.0}

    overlap = len(a_bg & c_bg) / len(a_bg)
    return {
        "ok": overlap >= min_overlap,
        "reason": "ok" if overlap >= min_overlap else "low_overlap",
        "overlap": round(overlap, 4),
    }


# 生成后处理
def postprocess_answer(answer: str, context: str) -> str:
    safety = check_safety(answer)
    hallucination = check_hallucination(answer, context)
    final = answer

    if not safety["ok"]:
        final = SAFETY_BLOCKED
    elif not hallucination["ok"]:
        final = HALLUCINATION_BLOCKED
    return final

# 对外api提供的方法

# 重建索引
_db_lock = threading.Lock()
def index_medical_to_milvus() -> int:
    with _db_lock:
        by_dept = load_medical_qa_by_dept(config.medical_all_data_path)
        # 加载嵌入模型
        _get_gpu_embed_model()
        # 统计所有科室累计入库的条数
        total = 0
        for dept in list(by_dept.keys()):
            qa_list = by_dept.pop(dept)
            if not dept or not qa_list:
                continue
            print(f"\n构建科室知识库：{dept} ({len(qa_list)}条)")
            init_medical_db(dept)
            total += vectorize_and_insert_stream(qa_list)
            _release_collection_only()
            gc.collect()
        print(f"\n 全科室累计入库 {total}条")
        return total

# 补全每个环节耗时的
def _finsh_timings(timings : Dict[str, float]) -> Dict[str, float]:
    keys = {"intent", "route", "search", "dedup", "rerank", "postprocess"}

    out = {k: float(timings.get(k, 0.0))  for k in keys }
    out["total"] = round(sum(out[k] for k in keys), 1)
    return out



# 医疗问答
def query_medical(question : str) -> dict:
    # 意图识别->路由->检索->上下文拼接->LLM->生成后处理

    # 各个环节的耗时时间
    timings: Dict[str, float] = {}

    with _db_lock:
        _get_gpu_embed_model()
        # 1. 意图识别
        t0 = time.perf_counter()
        dept = recognize_intent(question)
        timings["intent"] = _ms_since(t0)

        # 2. 科室路由
        t0 = time.perf_counter()
        route = route_query(dept)
        timings["route"] = _ms_since(t0)

        if not route.get("ok"):
            reason = route.get("reason") or "未能识别问题所属科室"
            return {
                "answer": f"{reason}，请换个问法或先重建索引。",
                "source": "",
                "department": route.get("dept") or "",
                "route": route,
                "timings": _finsh_timings(timings),
            }

        # 3. 检索
        hits = search_medical(question=question, route=route, timings=timings)
        if not hits:
            return {
                "answer": "未检索到相关文档，请换个问法或确认该科室索引已构建。",
                "source": "",
                "department": route["dept"],
                "route": route,
                "timings": _finsh_timings(timings),
            }

        # 4. 整理
        sources = []
        for rank, hit in enumerate(hits, start=1):
            # 获取hit的实例
            entity = hit.get("entity")
            sources.append(
                {
                    "rank": rank,
                    "source": round(
                        float(
                            hit.get("rerank_score", 1.0 - hit.get("distance"))
                        ),
                        4,
                    ),
                    "text": entity.get("text"),
                    "metadata":{
                        "question": entity.get("question"),
                        "id": entity.get("id"),
                        "department": route["dept"],
                        "db_name": route["db_name"]
                    },

                }
            )
        # 5. 拼装提示词
        context = build_context_from_hits(hits)
        prompt = PROMPT_TEMPLATE.format(context=context, question=question)

    answer = get_answer(prompt)

    # 6. 生成后处理环节
    t0 = time.perf_counter()
    final_answer = postprocess_answer(answer, context)
    timings["postprocess"] = _ms_since(t0)

    return {
        "answer": final_answer,
        "source": "" if final_answer in (NO_DOC_ANSWER, SAFETY_BLOCKED, HALLUCINATION_BLOCKED) else sources,
        "department": route["dept"],
        "route": route,
        "timings": _finsh_timings(timings)
    }