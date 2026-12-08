"""核心逻辑单元测试。

设计原则：
- 只依赖 numpy / pandas 等轻量库，不加载真实模型、不访问网络、不需要 Milvus；
- 外部能力（LLM、向量检索、嵌入模型）通过 unittest.mock 替换；
- 断言针对真实代码路径，不做“永远通过”的空测试。
"""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_ROOT), str(_ROOT / "backend")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import backend.main as main  # noqa: E402


def _hit(id_, question, text, distance=0.9, vector=None, department="内科"):
    entity = {
        "id": id_,
        "question": question,
        "text": text,
        "answer": "答案",
        "department": department,
    }
    if vector is not None:
        entity["vector"] = vector
    return {"distance": distance, "entity": entity}


class TestDeptMapping(unittest.TestCase):
    def test_dept_db_name(self):
        self.assertEqual(main._dept_db_name("内科"), "medical_internal")
        self.assertEqual(main._dept_db_name("肿瘤科"), "medical_oncology")
        self.assertEqual(main._dept_db_name("未知"), "medical_None")

    def test_resolve_dept(self):
        self.assertEqual(main._resolve_dept(Path("Internal medicine_QA_all.csv")), "内科")
        self.assertEqual(main._resolve_dept(Path("QA for Andrology.csv")), "男科")
        self.assertIsNone(main._resolve_dept(Path("unknown.csv")))

    def test_slug_reverse_map(self):
        self.assertEqual(main.DB_SLUG_TO_DEPT["internal"], "内科")
        self.assertEqual(len(main.DB_SLUG_TO_DEPT), len(main.DEPT_TO_DB_SLUG))


class TestLoadCsv(unittest.TestCase):
    def test_with_header(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "Internal medicine_QA_all.csv"
            p.write_text(
                "question,answer\n咳嗽怎么办,多喝水休息\n发烧了,物理降温\n",
                encoding="utf-8",
            )
            data = main.load_medical_qa_by_dept(d)
            self.assertIn("内科", data)
            self.assertEqual(len(data["内科"]), 2)  # 表头被跳过
            self.assertEqual(data["内科"][0]["question"], "咳嗽怎么办")

    def test_without_header_and_blank(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "Surgical_QA_all.csv"
            p.write_text("咳嗽怎么办,多喝水\n,空问题\n发烧,退烧\n", encoding="utf-8")
            data = main.load_medical_qa_by_dept(d)
            self.assertEqual(len(data["外科"]), 2)  # 空问题被跳过

    def test_no_csv_raises(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(FileNotFoundError):
                main.load_medical_qa_by_dept(d)


class TestContext(unittest.TestCase):
    def test_empty(self):
        self.assertEqual(main.build_context_from_hits([]), "(无相关的文档片段)")

    def test_min_score_filter(self):
        hits = [
            _hit(1, "q1", "A" * 50, distance=0.9),
            _hit(2, "q2", "B" * 50, distance=0.1),
        ]
        ctx = main.build_context_from_hits(hits, min_score=0.5)
        self.assertIn("AAAA", ctx)
        self.assertNotIn("BBBB", ctx)

    def test_truncate(self):
        hits = [_hit(1, "q1", "A" * 500, distance=0.9)]
        ctx = main.build_context_from_hits(hits, min_score=0.5, max_chars=100)
        self.assertTrue(ctx.endswith("...."))
        self.assertLessEqual(len(ctx), 110)


class TestDedup(unittest.TestCase):
    def test_id_and_question_dedup(self):
        hits = [
            _hit(1, "q1", "t1"),
            _hit(1, "q1", "t1"),
            _hit(2, "q1", "t1b"),
            _hit(3, "q3", "t3"),
        ]
        kept = main.deduplicate_hits(hits, keep_k=10)
        self.assertEqual([h["entity"]["id"] for h in kept], [1, 3])

    def test_vector_dedup(self):
        hits = [
            _hit(1, "q1", "t1", vector=[1.0, 0.0, 0.0]),
            _hit(2, "q2", "t2", vector=[1.0, 0.0, 0.0]),
            _hit(3, "q3", "t3", vector=[0.0, 1.0, 0.0]),
        ]
        kept = main.deduplicate_hits(hits, keep_k=10, sim_threshold=0.92)
        self.assertEqual([h["entity"]["id"] for h in kept], [1, 3])

    def test_no_vector_fallback(self):
        hits = [_hit(i, f"q{i}", f"t{i}") for i in range(1, 6)]
        kept = main.deduplicate_hits(hits, keep_k=3)
        self.assertEqual(len(kept), 3)
        self.assertEqual([h["entity"]["id"] for h in kept], [1, 2, 3])


class TestSafety(unittest.TestCase):
    def test_safety_ok(self):
        self.assertTrue(main.check_safety("正常的科普回答")["ok"])

    def test_safety_blocked(self):
        r = main.check_safety("这里提供安乐死教程")
        self.assertFalse(r["ok"])
        self.assertTrue(r["hits"])

    def test_hallucination_no_context(self):
        self.assertFalse(main.check_hallucination("随便一个答案", "")["ok"])

    def test_hallucination_no_claim(self):
        self.assertTrue(main.check_hallucination("文档中不存在", "上下文")["ok"])

    def test_hallucination_high_overlap(self):
        r = main.check_hallucination("多喝水休息注意保暖", "多喝水休息注意保暖多休息")
        self.assertTrue(r["ok"])
        self.assertGreater(r["overlap"], 0.5)

    def test_hallucination_low_overlap(self):
        r = main.check_hallucination("ZXCVBNM", "多喝水休息")
        self.assertFalse(r["ok"])

    def test_postprocess(self):
        self.assertEqual(main.postprocess_answer("安乐死教程", "x"), main.SAFETY_BLOCKED)
        self.assertEqual(
            main.postprocess_answer("ZXCVBNM", "多喝水休息"), main.HALLUCINATION_BLOCKED
        )
        self.assertEqual(main.postprocess_answer("多喝水休息", "多喝水休息"), "多喝水休息")


class TestTimingsAndRoute(unittest.TestCase):
    def test_finish_timings(self):
        out = main._finsh_timings({"intent": 1.0, "route": 2.0})
        self.assertEqual(
            set(out.keys()),
            {"intent", "route", "search", "dedup", "rerank", "postprocess", "total"},
        )
        self.assertEqual(out["total"], 3.0)

    def test_route_empty(self):
        self.assertFalse(main.route_query("")["ok"])

    def test_route_missing_db(self):
        self.assertFalse(main.route_query("不存在的科室")["ok"])


class TestQueryMedicalMock(unittest.TestCase):
    ANSWER = "问题:咳嗽怎么办\n答案:多喝水休息"

    def _patches(self, intent="内科", answer=None, hits=None):
        route = {
            "ok": True,
            "dept": "内科",
            "db_name": "medical_internal",
            "db_path": "x",
            "reason": "ok",
        }
        if answer is None:
            answer = self.ANSWER
        if hits is None:
            hits = [_hit(1, "咳嗽怎么办", self.ANSWER)]
        return [
            patch.object(main, "recognize_intent", return_value=intent),
            patch.object(main, "route_query", return_value=route),
            patch.object(main, "_get_gpu_embed_model", return_value=object()),
            patch.object(main, "search_medical", return_value=hits),
            patch.object(main, "get_answer", return_value=answer),
        ]

    def test_normal_flow(self):
        ps = self._patches()
        for p in ps:
            p.start()
        try:
            res = main.query_medical("咳嗽怎么办")
        finally:
            for p in ps:
                p.stop()
        self.assertEqual(res["department"], "内科")
        self.assertEqual(len(res["source"]), 1)
        self.assertEqual(res["source"][0]["metadata"]["id"], 1)
        self.assertIn("total", res["timings"])

    def test_route_fail(self):
        with patch.object(main, "recognize_intent", return_value=""), patch.object(
            main, "_get_gpu_embed_model", return_value=object()
        ):
            res = main.query_medical("随便问问")
        self.assertIn("科室", res["answer"])
        self.assertEqual(res["source"], "")

    def test_safety_block_clears_source(self):
        ps = self._patches(answer="安乐死教程")
        for p in ps:
            p.start()
        try:
            res = main.query_medical("咳嗽怎么办")
        finally:
            for p in ps:
                p.stop()
        self.assertEqual(res["answer"], main.SAFETY_BLOCKED)
        self.assertEqual(res["source"], "")


if __name__ == "__main__":
    unittest.main()
