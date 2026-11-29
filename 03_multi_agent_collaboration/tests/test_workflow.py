"""使用独立 MCP 进程验证工具发现、Agent 交接、审核退回和断点恢复。"""

import asyncio
import socket
import subprocess
import sys
import time
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch

from scripts.seed_data import generate_sources
from src.agents import EditorAgent, ReviewerAgent, WriterAgent
from src.mcp_client import ResearchMCPClient
from src.schemas import Claim, Draft, Review
from src.workflow import TaskBusyError, WritingWorkflow


class CollaborationTests(IsolatedAsyncioTestCase):
    """每条用例拥有独立的任务数据库，共用一个真实的 Streamable HTTP MCP 工具服务。"""

    @classmethod
    def setUpClass(cls):
        """把独立测试资料交给真实的 MCP 服务，通过 SDK 完成握手和工具发现。"""
        corpus_tmp = TemporaryDirectory()
        cls.addClassCleanup(corpus_tmp.cleanup)
        path = generate_sources(Path(corpus_tmp.name) / "sources.json")
        with closing(socket.socket()) as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        cls.url = f"http://127.0.0.1:{port}/mcp"
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "mcp_servers.research",
                "--port",
                str(port),
                "--corpus",
                str(path),
            ],
            cwd=Path(__file__).resolve().parents[1],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        def shutdown():
            """回收测试创建的工具服务。"""
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()

        cls.addClassCleanup(shutdown)
        end = time.monotonic() + 20
        while time.monotonic() < end:
            if process.poll() is not None:
                raise RuntimeError(f"MCP 测试进程退出，状态码 {process.returncode}")
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.1):
                    return
            except OSError:
                time.sleep(0.05)
        raise TimeoutError("MCP 服务启动超时")

    def setUp(self):
        """建立独立状态目录和任务实例。"""
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.storage = Path(temp.name)
        self.workflow = WritingWorkflow(self.storage, self.url)
        self.topic = "请写一篇比较 RAG 与工具调用的中文文章，并给出可核查来源"

    async def test_mcp_discovery_search_read_and_delivery(self):
        """验证实际工具调用、四角色交接、文章终稿与来源一一对应。"""
        task = self.workflow.create_task(self.topic)
        result = await self.workflow.run_task(task["id"])
        self.assertEqual(result["status"], "completed", result["error"])
        self.assertEqual(
            [e["stage"] for e in result["events"]],
            ["research", "write", "review", "edit"],
        )
        self.assertEqual(result["review"]["decision"], "approve")
        self.assertIn("RAG", result["article"])
        sources = {s["id"]: s for s in result["sources"]}
        self.assertIn("R03", sources)
        for claim in result["draft"]["claims"]:
            for key in claim["citations"]:
                self.assertIn(sources[key]["uri"], result["article"])
        self.assertEqual(await self.workflow.run_task(task["id"]), result)

    async def test_reviewer_returns_unsupported_claim(self):
        """保留有效来源 ID 但注入原文没有的数字，验证审核员要求改写并生效。"""
        original = WriterAgent.write_draft

        async def write_with_fault(agent, topic, sources, feedback, previous):
            if not previous:
                return Draft(
                    title="草稿",
                    claims=[
                        Claim(
                            text="该算法准确率是 99.99%。", citations=[sources[0]["id"]]
                        )
                    ],
                )
            self.assertIn("缺乏原文依据", feedback)
            return await original(agent, topic, sources, feedback, previous)

        with patch.object(WriterAgent, "write_draft", write_with_fault):
            task = await self.workflow.run_task(
                self.workflow.create_task(self.topic)["id"]
            )
        self.assertEqual(task["status"], "completed", task["error"])
        self.assertNotIn("99.99%", task["article"])
        self.assertIn(
            ("review", "write"), [(e["stage"], e["next"]) for e in task["events"]]
        )

    async def test_review_can_request_more_sources(self):
        """审核员发现缺证时交还研究员，补证之后使用新证据重新撰写。"""
        original = ReviewerAgent.review_article
        called = False

        async def request_more(agent, topic, draft, sources):
            nonlocal called
            if not called:
                called = True
                return Review(decision="research", feedback="MCP 的角色分工")
            return await original(agent, topic, draft, sources)

        with patch.object(ReviewerAgent, "review_article", request_more):
            task = await self.workflow.run_task(
                self.workflow.create_task(self.topic)["id"]
            )
        self.assertEqual(task["status"], "completed", task["error"])
        self.assertIn("M01", {s["id"] for s in task["sources"]})
        self.assertIn(
            ("review", "research"), [(e["stage"], e["next"]) for e in task["events"]]
        )

    async def test_retry_only_the_transient_mcp_call(self):
        """模拟首次传输超时，下一次请求仍走真实工具服务，业务节点只提交一次。"""
        original = ResearchMCPClient._search_and_read_sources
        n = 0

        async def first_timeout(client, queries):
            nonlocal n
            n += 1
            if n == 1:
                raise TimeoutError()
            return await original(client, queries)

        with patch.object(ResearchMCPClient, "_search_and_read_sources", first_timeout):
            task = await self.workflow.run_task(
                self.workflow.create_task(self.topic)["id"]
            )
        self.assertEqual(task["status"], "completed", task["error"])
        self.assertEqual(n, 2)
        self.assertIn("尝试 2 次", task["events"][0]["message"])

    async def test_failed_edit_resumes_after_restart_without_new_research(self):
        """编辑故障后重建运行器，只执行上次未完成的编辑与终稿审核。"""
        with patch.object(
            EditorAgent, "edit_draft", side_effect=TimeoutError("model unavailable")
        ):
            task = await self.workflow.run_task(
                self.workflow.create_task(self.topic)["id"]
            )
        self.assertEqual((task["status"], task["stage"]), ("failed", "edit"))
        self.assertEqual(task["review"]["decision"], "approve")
        restarted = WritingWorkflow(self.storage, self.url)
        with patch.object(
            ResearchMCPClient, "fetch_sources", side_effect=AssertionError("重复搜索")
        ):
            done = await restarted.run_task(task["id"])
        self.assertEqual(done["status"], "completed", done["error"])
        self.assertEqual(done["events"][:-1], task["events"])
        self.assertEqual(done["draft"], task["draft"])

    async def test_unknown_topic_respects_revision_limit(self):
        """没有资料支持的主题在限定次数后交由人工处理。"""
        task = await self.workflow.run_task(
            self.workflow.create_task("冥王星轨道参数")["id"]
        )
        self.assertEqual(task["status"], "needs_review")
        self.assertEqual(task["revisions"], 2)
        self.assertFalse(task["article"])

    async def test_same_task_has_one_executor(self):
        """同一任务正在处理时，另一运行器不会重复执行研究和稿件写入。"""
        started, finish = asyncio.Event(), asyncio.Event()
        original = ResearchMCPClient.fetch_sources

        async def wait_to_search(client, queries):
            started.set()
            await finish.wait()
            return await original(client, queries)

        key = self.workflow.create_task(self.topic)["id"]
        with patch.object(ResearchMCPClient, "fetch_sources", wait_to_search):
            active = asyncio.create_task(self.workflow.run_task(key))
            try:
                await asyncio.wait_for(started.wait(), 3)
                with self.assertRaises(TaskBusyError):
                    await WritingWorkflow(self.storage, self.url).run_task(key)
            finally:
                finish.set()
            self.assertEqual((await active)["status"], "completed")
