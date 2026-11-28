"""通过 HTTP 验证 Hybrid 真实索引的热更新、切分选项与上传保护。"""

from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic, sleep
from unittest import TestCase
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient
from llama_index.core.embeddings import MockEmbedding

from api import create_app
from src.config import ModelConfig
from src.knowledge_base import KnowledgeBase, IndexNotReadyError
from src.service import HybridQAService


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
                    "src.service.make_embedding",
                    return_value=MockEmbedding(embed_dim=8),
                ),
                patch("src.service.model_config", return_value=cfg),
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
                # 同时修改有效文档并写入坏文件，区分旧索引和磁盘上的新正文。
                (corpus / "broken.docx").write_bytes(b"invalid")
                (corpus / "example.md").write_text("# A\nNew value")
                failed = self.wait(client, "error")
                self.assertTrue(failed["serving"])
                self.assertEqual(failed["revision"], updated["revision"])
                self.assertEqual(
                    client.get("/v1/documents").json()["documents"], ["example.md"]
                )
                reranked = dict(params, mode="hybrid_rerank", generate=True)
                llm = Mock()
                llm.chat.return_value.message.content = (
                    '{"status":"answered","answer":"Replacement [1]","citations":[1]}'
                )
                with (
                    patch("src.service.DashScopeReranker") as make_reranker,
                    patch("src.service.make_llm", return_value=llm),
                ):
                    make_reranker.return_value.rank.return_value = [(0, 0.9)]
                    old = client.post("/v1/queries", json=reranked)
                    self.assertEqual(old.status_code, 200)
                    self.assertEqual(old.json()["revision"], updated["revision"])
                    outputs = old.json()["outputs"]
                    self.assertIn("rerank", outputs["hits"][0]["routes"])
                    generation = outputs["generation"]
                    self.assertEqual(generation["citations"], [1])
                    self.assertIn("Replacement", generation["evidence"][0]["text"])
                    self.assertNotIn("New value", llm.chat.call_args.args[0][1].content)
                (corpus / "broken.docx").unlink()
                recovered = self.wait(client, previous=updated["revision"])
                current = client.post("/v1/queries", json=params).json()
                self.assertEqual(current["revision"], recovered["revision"])
                self.assertIn("New value", current["outputs"]["hits"][0]["text"])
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
                tuned = self.wait(client, previous=recovered["revision"])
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

    def test_failed_settings_change_keeps_serving_and_retries(self):
        """直接调用知识库，复查配置重建失败、保留已有查询及无须重新提交的重试。"""
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus = root / "corpus"
            corpus.mkdir()
            (corpus / "guide.md").write_text("# Limits\n\nMaximum size is 15 MB.")
            fail_build = Event()
            cfg = ModelConfig("dashscope", "test", "http://localhost", "test")

            def build(corpus, storage, **options):
                """只对显式重建注入故障，正常的构建与查询走生产代码。"""
                if options.get("rebuild") and fail_build.is_set():
                    raise OSError("index storage unavailable")
                return HybridQAService.from_corpus(corpus, storage, **options)

            kb = KnowledgeBase(corpus, root / "storage", 0.05, build)

            def await_state(state):
                """直接通过知识库状态等待后台构建结束。"""
                end = monotonic() + 8
                while monotonic() < end:
                    if kb.status()["state"] == state:
                        return
                    sleep(0.01)
                self.fail(kb.status())

            with (
                patch(
                    "src.service.make_embedding",
                    return_value=MockEmbedding(embed_dim=8),
                ),
                patch("src.service.model_config", return_value=cfg),
            ):
                with self.assertRaises(IndexNotReadyError):
                    kb.get_query_service()
                kb.start()
                try:
                    await_state("ready")
                    original = kb.get_query_service()
                    fail_build.set()
                    kb.update_index_settings(chunk_size=256, overlap=32, rebuild=True)
                    await_state("error")
                    self.assertIs(kb.get_query_service(), original)
                    old = kb.get_query_service().query("Maximum size", generate=False)
                    self.assertIn("15 MB", old["hits"][0]["text"])
                    fail_build.clear()
                    await_state("ready")
                    current = kb.get_query_service()
                    self.assertNotEqual(
                        current.settings["index_revision"],
                        original.settings["index_revision"],
                    )
                    self.assertEqual(current.settings["index_spec"]["chunk_size"], 256)
                    self.assertEqual(original.settings["index_spec"]["chunk_size"], 512)
                finally:
                    kb.close()
