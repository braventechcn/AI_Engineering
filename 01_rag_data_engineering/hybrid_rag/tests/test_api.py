"""通过 HTTP 验证 Hybrid 真实索引的热更新、切分选项与上传保护。"""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from unittest import TestCase
from unittest.mock import patch

from fastapi.testclient import TestClient
from llama_index.core.embeddings import MockEmbedding

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from hybrid_rag.api import create_app
from hybrid_rag.src.config import ModelConfig


class HybridApiTests(TestCase):
    """模型向量由本地替身生成，使用生产建库、混合检索 及 FastAPI 路由。"""

    def wait(self, client, state="ready", previous=None):
        """等待监听器发布目标状态，超时时给出当前状态。"""
        deadline = monotonic() + 8
        while monotonic() < deadline:
            info = client.get("/v1/knowledge-base").json()
            if info["state"] == state and (
                previous is None or info["revision"] != previous
            ):
                return info
            sleep(0.03)
        self.fail(info)

    def test_upload_edit_failure_reconfigure_delete(self):
        """验证增删改、拒绝覆盖、失败时继续查询和新配置在下次建库时复用。"""
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus = root / "data"
            cfg = ModelConfig("dashscope", "test", "http://localhost", "test")
            with (
                patch(
                    "hybrid_rag.src.service.make_embedding",
                    return_value=MockEmbedding(embed_dim=8),
                ),
                patch("hybrid_rag.src.service.model_config", return_value=cfg),
                TestClient(
                    create_app(corpus, root / "storage", 0.05, reports=root / "reports")
                ) as client,
            ):
                self.wait(client, "empty")
                headers = {"If-None-Match": "*"}
                url = "/v1/documents/example.md"
                self.assertEqual(
                    client.put(
                        url, content=b"# A\nOriginal value", headers=headers
                    ).status_code,
                    202,
                )
                initial = self.wait(client)
                self.assertEqual(
                    client.put(url, content=b"other", headers=headers).status_code, 412
                )
                (corpus / "example.md").write_text("# A\nReplacement value")
                updated = self.wait(client, previous=initial["revision"])
                params = dict(question="Replacement", mode="hybrid", generate=False)
                response = client.post("/v1/queries", json=params).json()
                self.assertEqual(response["revision"], updated["revision"])
                self.assertIn("Replacement", response["outputs"]["hits"][0]["text"])
                (corpus / "broken.docx").write_bytes(b"invalid")
                self.wait(client, "error")
                self.assertEqual(
                    client.post("/v1/queries", json=params).json()["revision"],
                    updated["revision"],
                )
                (corpus / "broken.docx").unlink()
                self.wait(client)
                settings = {"chunk_size": 256, "overlap": 32}
                self.assertEqual(
                    client.put(
                        "/v1/knowledge-base/index-settings", json=settings
                    ).status_code,
                    409,
                )
                self.assertEqual(
                    client.put(
                        "/v1/knowledge-base/index-settings",
                        json={**settings, "rebuild": True},
                    ).status_code,
                    202,
                )
                tuned = self.wait(client, previous=updated["revision"])
                (corpus / "extra.md").write_text("# B\nExtra data")
                extra = self.wait(client, previous=tuned["revision"])
                self.assertEqual(extra["index_settings"]["chunk_size"], 256)
                self.assertEqual(client.delete(url).status_code, 202)
                self.wait(client, previous=extra["revision"])
                self.assertEqual(
                    client.get("/v1/documents").json()["documents"], ["extra.md"]
                )
                (corpus / "extra.md").unlink()
                self.wait(client, "empty")
                self.assertEqual(
                    client.post("/v1/queries", json=params).status_code, 503
                )
