"""在临时目录中测试自动索引的发布语义和 REST 协议，不调用模型服务。"""

from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from types import SimpleNamespace
from unittest import TestCase
from fastapi.testclient import TestClient
from hybrid_rag.src.config import digest
from hybrid_rag.src.loaders import fingerprints
from graph_rag.api import create_app


class LocalSnapshot:
    """以文件内容作为可辨识的快照，隔离轮询与发布逻辑。"""

    def __init__(self, corpus, storage):
        """在构建阶段冻结文本、文件指纹及版本，模拟解析错误。"""
        files = fingerprints(corpus)
        self.text = {k: (corpus / k).read_text() for k in files}
        if "broken.md" in files:
            raise ValueError("模拟不可解析的文件")
        self.settings = dict(index_revision=digest(files), nodes=len(files), edges=0)
        self.retriever = SimpleNamespace(manifest=dict(files=files))

    def query(self, question):
        """返回本版内容，使测试可以检查查询读取的版本。"""
        return self.text


class ApiTests(TestCase):
    """覆盖 REST 写入、直接修改、解析失败、删除以及最后一个文档被移除。"""

    def await_state(self, client, state, count, previous=None):
        """等待短轮询发布符合预期的版本，超时报告最后一次观察。"""
        end = monotonic() + 5
        while monotonic() < end:
            observed = client.get("/v1/knowledge-base").json()
            if (
                observed["state"] == state
                and observed["documents"] == count
                and (previous is None or observed["revision"] != previous)
            ):
                return observed
            sleep(0.02)
        self.fail(observed)

    def test_hot_updates(self):
        """自动感知外部编辑，切换快照，失败时保留旧版，清空后停止返回旧证据。"""
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "corpus"
            root.mkdir()
            with TestClient(
                create_app(root, Path(tmp) / "storage", 0.05, LocalSnapshot)
            ) as client:
                self.await_state(client, "empty", 0)
                self.assertEqual(
                    client.post("/v1/queries", json={"question": "q"}).status_code, 503
                )
                self.assertEqual(
                    client.put("/v1/documents/item.md", content=b"first").status_code,
                    202,
                )
                first = self.await_state(client, "ready", 1)
                (root / "item.md").write_text("second")
                second = self.await_state(client, "ready", 1, first["revision"])
                (root / "broken.md").write_text("invalid")
                failed = self.await_state(client, "error", 1)
                self.assertEqual(failed["revision"], second["revision"])
                response = client.post("/v1/queries", json={"question": "q"}).json()
                self.assertEqual(response["outputs"], {"item.md": "second"})
                self.assertEqual(response["revision"], second["revision"])
                (root / "broken.md").unlink()
                self.await_state(client, "ready", 1)
                self.assertEqual(
                    client.get("/v1/documents").json(), {"documents": ["item.md"]}
                )
                self.assertEqual(
                    client.put("/v1/documents/.env", content=b"x").status_code, 400
                )
                self.assertEqual(
                    client.post("/v1/queries", json={"question": "  "}).status_code, 422
                )
                self.assertEqual(
                    client.delete("/v1/documents/item.md").status_code, 202
                )
                self.await_state(client, "empty", 0)
