"""在临时目录中测试自动索引的发布语义和 REST 协议，不调用模型服务。"""

from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch
import json
import re
from unittest import TestCase
from fastapi.testclient import TestClient
from llama_index.core.embeddings import MockEmbedding
from src.graph import EXTRACT
from api import create_app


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
            cfg = SimpleNamespace(identity={"provider": "local", "model": "test"})
            with (
                patch(
                    "src.service.make_embedding",
                    return_value=MockEmbedding(embed_dim=8),
                ),
                patch("src.service.model_config", return_value=cfg),
                patch("src.service.JSONChatClient") as model,
                TestClient(create_app(root, Path(tmp) / "storage", 0.05)) as client,
            ):
                model.return_value.identity = cfg.identity
                model.return_value.ask.return_value = {
                    "answer": "second",
                    "citations": [1],
                }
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
                (root / "broken.docx").write_bytes(b"invalid")
                failed = self.await_state(client, "error", 1)
                self.assertEqual(failed["revision"], second["revision"])
                response = client.post("/v1/queries", json={"question": "q"}).json()
                self.assertIn(
                    "second", response["outputs"]["graph"]["evidence"][0]["text"]
                )
                self.assertEqual(response["revision"], second["revision"])
                (root / "broken.docx").unlink()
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

    def test_graph_failure_serves_previous_paths_and_answer(self):
        """文本索引成功而关系抽取失败时，两组仍使用旧证据，重试成功后一起切换。"""
        with TemporaryDirectory() as tmp:
            corpus = Path(tmp) / "corpus"
            storage = Path(tmp) / "storage"
            corpus.mkdir()
            (corpus / "Atlas Hall.md").write_text(
                "# Atlas Hall\n\nAtlas Hall is in Cedar Bay."
            )
            (corpus / "North County.md").write_text(
                "# North County\n\nNorth County owns Atlas Hall."
            )
            bay = corpus / "Cedar Bay.md"
            original = "# Cedar Bay\n\nCedar Bay belongs to North County. Its ferry is Juniper."
            bay.write_text(original)
            fail_extraction = Event()

            def model_reply(prompt, content):
                """仅替代模型传输，检索、图遍历、证据编号和版本发布都走实际代码。"""
                if prompt == EXTRACT:
                    if fail_extraction.is_set():
                        raise RuntimeError("relation extraction unavailable")
                    return {
                        "relations": [
                            {"id": row["id"], "predicate": "mentions"}
                            for row in json.loads(content)
                        ]
                    }
                for number, block in re.findall(
                    r"^\[(\d+)\] (.*?)(?=^\[\d+\] |\Z)", content, re.M | re.S
                ):
                    if match := re.search(r"Its ferry is (\w+)", block):
                        return {"answer": match[1], "citations": [int(number)]}
                return {"answer": "noanswer", "citations": []}

            cfg = SimpleNamespace(identity={"provider": "local", "model": "test"})
            with (
                patch("src.service.model_config", return_value=cfg),
                patch(
                    "src.service.make_embedding",
                    return_value=MockEmbedding(embed_dim=8),
                ),
                patch("src.service.JSONChatClient") as make_model,
            ):
                make_model.return_value.identity = cfg.identity
                make_model.return_value.ask.side_effect = model_reply
                with TestClient(create_app(corpus, storage, 0.1)) as client:
                    first = self.await_state(client, "ready", 3)
                    params = {"question": "Which ferry serves the city of Atlas Hall?"}
                    before = client.post("/v1/queries", json=params).json()
                    self.assertTrue(before["outputs"]["graph"]["paths"])
                    fail_extraction.set()
                    bay.write_text(original.replace("Juniper", "Willow"))
                    failed = self.await_state(client, "error", 3)
                    self.assertTrue(failed["serving"])
                    self.assertEqual(failed["error"], "RuntimeError")
                    self.assertEqual(failed["revision"], first["revision"])
                    # 新文本索引已落盘，但图还未建成，在线查询必须继续读旧版本。
                    new_revision = (
                        (storage / "hybrid_index" / "CURRENT").read_text().strip()
                    )
                    self.assertNotEqual(new_revision, first["revision"])
                    during = client.post("/v1/queries", json=params)
                    self.assertEqual(during.status_code, 200)
                    self.assertEqual(during.json(), before)
                    fail_extraction.clear()
                    self.assertEqual(
                        client.post("/v1/knowledge-base/reindex").status_code, 202
                    )
                    self.await_state(client, "ready", 3, first["revision"])
                    after = client.post("/v1/queries", json=params).json()
                    self.assertEqual(after["revision"], new_revision)
                    for response, expected in ((before, "Juniper"), (after, "Willow")):
                        for group in response["outputs"].values():
                            answer = group["generation"]
                            self.assertEqual(answer["answer"], expected)
                            cited = group["evidence"][answer["citations"][0] - 1]
                            self.assertIn(expected, cited["text"])
