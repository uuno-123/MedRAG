"""接口层测试（不触发真实模型与向量检索）。

仅校验参数校验、路由与 OpenAPI 文档可访问性。
"""
import sys
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_ROOT), str(_ROOT / "backend")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from fastapi.testclient import TestClient

    from backend.api import app

    _CLIENT_ERR = None
except Exception as exc:  # pragma: no cover - 环境缺少 TestClient 依赖时跳过
    TestClient = None
    app = None
    _CLIENT_ERR = exc


class TestApi(unittest.TestCase):
    def setUp(self):
        if TestClient is None:
            self.skipTest(f"TestClient 不可用：{_CLIENT_ERR}")
        self.client = TestClient(app)

    def test_empty_question_returns_400(self):
        r = self.client.post("/api/ask", json={"question": ""})
        self.assertEqual(r.status_code, 400)

    def test_docs_available(self):
        r = self.client.get("/docs")
        self.assertEqual(r.status_code, 200)

    def test_openapi_has_routes(self):
        r = self.client.get("/openapi.json")
        self.assertEqual(r.status_code, 200)
        paths = r.json().get("paths", {})
        self.assertIn("/api/ask", paths)
        self.assertIn("/api/rebuild-index", paths)


if __name__ == "__main__":
    unittest.main()
