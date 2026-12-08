import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE / "backend"))
sys.path.insert(0, str(BASE))

import config
import milvus

print("milvus 模块文件:", milvus.__file__)

client = milvus.use_db("medical_internal")
print("collections:", client.list_collections())

info = client.describe_collection("qa")
print("fields:", [f["name"] for f in info["fields"]])
print("enable_dynamic_field:", info.get("enable_dynamic_field"))

try:
    print("index:", client.describe_index(collection_name="qa", index_name=""))
except Exception as e:
    print("describe_index failed:", e)

print("stats:", client.get_collection_stats(collection_name="qa"))

print("--- 不加载模型，直接读一条记录，验证库里是否存了文本 ---")
try:
    client.load_collection(collection_name="qa")
    print("load 完成")
    sample = client.query(
        collection_name="qa",
        filter="id > 0",
        output_fields=["id", "text", "question", "department"],
        limit=1,
    )
    for row in sample:
        print("sample keys:", list(row.keys()))
        print("sample text:", str(row.get("text"))[:100])
except Exception as e:
    print("query sample failed:", e)

from main import _get_gpu_embed_model

emb = _get_gpu_embed_model()
qv = emb.get_text_embedding("咳嗽了怎么办")

res = client.search(
    collection_name="qa",
    data=[qv],
    limit=10,
    output_fields=["question", "text", "department"],
)

for h in res[0]:
    ent = h.get("entity") or {}
    print("entity keys:", list(ent.keys()))
    print(
        round(float(h["distance"]), 4),
        "|",
        str(ent.get("question"))[:40],
        "|",
        str(ent.get("text"))[:80],
    )