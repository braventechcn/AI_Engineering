"""多 Agent 写作状态图，使用 SQLite 持久化每个已完成节点的产物。"""

import asyncio
import json
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID, uuid4

from filelock import FileLock, Timeout
from langgraph.graph import END, START, StateGraph

from .agents import (
    EditorAgent,
    ResearcherAgent,
    ReviewerAgent,
    WriterAgent,
    render_article,
)
from .mcp_client import ResearchMCPClient
from .model_client import StructuredChatClient
from .schemas import Draft, Review, WritingState


class TaskBusyError(RuntimeError):
    """同一任务已有执行者。"""


class TaskStore:
    """每次状态转换通过一次事务提交，客户端轮询可读取上个完整阶段。"""

    def __init__(self, directory: Path):
        """创建可并发读取的任务数据库。"""
        self.directory = directory
        directory.mkdir(exist_ok=True, parents=True)
        self.database = directory / "tasks.sqlite3"
        with closing(sqlite3.connect(self.database)) as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute(
                "CREATE TABLE IF NOT EXISTS tasks (id TEXT PRIMARY KEY, state TEXT NOT NULL)"
            )
            connection.commit()

    def save_task(self, state: WritingState) -> None:
        """覆盖一条完整且可恢复的任务记录。"""
        with closing(sqlite3.connect(self.database)) as connection:
            connection.execute(
                "INSERT INTO tasks(id, state) VALUES (?, ?) ON CONFLICT(id) DO UPDATE SET state=excluded.state",
                (state["id"], json.dumps(state, ensure_ascii=False)),
            )
            connection.commit()

    def get_task(self, task_id: str) -> WritingState:
        """按任务 ID 读取记录，不存在时交由 API 映射为 404。"""
        with closing(sqlite3.connect(self.database)) as connection:
            row = connection.execute(
                "SELECT state FROM tasks WHERE id=?", (task_id,)
            ).fetchone()
        if row is None:
            raise KeyError(task_id)
        return json.loads(row[0])

    def list_tasks(self) -> list[dict]:
        """返回最近创建的任务摘要，避免列表接口传输整篇文章和证据。"""
        with closing(sqlite3.connect(self.database)) as connection:
            rows = connection.execute(
                "SELECT state FROM tasks ORDER BY rowid DESC LIMIT 100"
            ).fetchall()
        summaries = []
        for row in rows:
            task = json.loads(row[0])
            summaries.append({k: task[k] for k in ("id", "topic", "stage", "status")})
        return summaries


class WritingWorkflow:
    """独立的写作任务运行器，允许在进程重启后从上一个完成的阶段继续执行。"""

    def __init__(
        self,
        storage: Path,
        mcp_url: str = "http://127.0.0.1:8532/mcp",
        model_mode: str = "local",
        max_revisions: int = 2,
    ):
        """配置持久化位置、MCP 端点、模型模式以及允许退回的次数。"""
        if model_mode not in {"local", "remote"}:
            raise ValueError("model_mode 必须为 local 或 remote")
        if not 0 <= max_revisions <= 5:
            raise ValueError("max_revisions 应介于 0 至 5")
        self.store = TaskStore(Path(storage))
        self.mcp_url = mcp_url
        self.model_mode = model_mode
        self.max_revisions = max_revisions

    def create_task(self, topic: str) -> WritingState:
        """建立待运行任务，返回可用于后续查询和恢复的 ID。"""
        topic = topic.strip()
        if not topic or len(topic) > 2000:
            raise ValueError("写作主题长度应介于 1 至 2000 个字符")
        state = WritingState(
            id=uuid4().hex,
            topic=topic,
            status="queued",
            stage="research",
            sources=[],
            draft={},
            review={},
            article="",
            events=[],
            error="",
            revisions=0,
            model_mode=self.model_mode,
        )
        self.store.save_task(state)
        return state

    def get_task(self, task_id: str) -> WritingState:
        """读取完整任务和各角色交接记录。"""
        return self.store.get_task(task_id)

    def list_tasks(self) -> list[dict]:
        """读取已创建的任务列表。"""
        return self.store.list_tasks()

    def _save_transition(
        self,
        state: WritingState,
        next_stage: str,
        message: str,
        *,
        status: str = "running",
        **changes,
    ) -> WritingState:
        """原子提交当前角色产物和下一角色，使失败重试始终使用同一份输入。"""
        event = {
            "stage": state["stage"],
            "next": next_stage,
            "message": message,
            "time": datetime.now(UTC).isoformat(),
        }
        updated = {
            **state,
            **changes,
            "stage": next_stage,
            "status": status,
            "error": "",
            "events": [*state["events"], event],
        }
        self.store.save_task(updated)
        return updated

    def _return_for_revision(self, state: WritingState, review: Review) -> WritingState:
        """按照审核决定退回补证或修改，达到上限时保留意见供人工复查。"""
        if state["revisions"] >= self.max_revisions:
            return self._save_transition(
                state,
                "done",
                review.feedback,
                status="needs_review",
                review=review.model_dump(),
            )
        next_stage = "research" if review.decision == "research" else "write"
        return self._save_transition(
            state,
            next_stage,
            review.feedback,
            review=review.model_dump(),
            revisions=state["revisions"] + 1,
        )

    def _build_graph(self, model_client: StructuredChatClient | None):
        """四个图节点各自负责一种产物，审核节点通过条件边决定退回或编辑。"""
        researcher = ResearcherAgent(model_client, ResearchMCPClient(self.mcp_url))
        writer = WriterAgent(model_client)
        reviewer = ReviewerAgent(model_client)
        editor = EditorAgent(model_client)

        async def research_node(state: WritingState) -> WritingState:
            """读取来源并记录检索词，无证据时触发有界补证。"""
            feedback = state["review"].get("feedback", "") if state["sources"] else ""
            found, queries, attempts = await researcher.collect_sources(
                state["topic"], feedback
            )
            if not found:
                review = Review(
                    decision="research",
                    feedback=f"资料库未找到支持主题的来源：{state['topic']}",
                )
                return self._return_for_revision(state, review)
            # 补证时保存先前已使用的来源，并让本次找到的来源排在前面。
            by_id = {row["id"]: row for row in [*found, *state["sources"]]}
            return self._save_transition(
                state,
                "write",
                f"MCP 工具读取 {len(found)} 个来源，尝试 {attempts} 次；检索词 {' / '.join(queries)}",
                sources=list(by_id.values()),
            )

        async def write_node(state: WritingState) -> WritingState:
            """保存当前草稿，提交给审核员。"""
            draft = await writer.write_draft(
                state["topic"],
                state["sources"],
                state["review"].get("feedback", ""),
                state["draft"],
            )
            return self._save_transition(
                state,
                "review",
                f"草拟 {len(draft.claims)} 个带引用的段落",
                draft=draft.model_dump(),
            )

        async def review_node(state: WritingState) -> WritingState:
            """根据草稿和证据决定进入编辑、补证或改写。"""
            verdict = await reviewer.review_article(
                state["topic"], Draft.model_validate(state["draft"]), state["sources"]
            )
            if verdict.decision != "approve":
                return self._return_for_revision(state, verdict)
            return self._save_transition(
                state, "edit", verdict.feedback, review=verdict.model_dump()
            )

        async def edit_node(state: WritingState) -> WritingState:
            """对编辑后的文字再次审核，只有通过后才提交最终文章。"""
            draft = Draft.model_validate(state["draft"])
            article = await editor.edit_draft(state["topic"], draft, state["sources"])
            verdict = await reviewer.review_article(
                state["topic"], article, state["sources"]
            )
            if verdict.decision != "approve":
                return self._return_for_revision(state, verdict)
            return self._save_transition(
                state,
                "done",
                "终稿已通过引用与事实复核",
                status="completed",
                article=render_article(article, state["sources"]),
                review=verdict.model_dump(),
            )

        nodes = {
            "research": research_node,
            "write": write_node,
            "review": review_node,
            "edit": edit_node,
        }
        graph_builder = StateGraph(WritingState)
        paths = {name: name for name in nodes}
        paths["done"] = END

        def route_by_stage(state: WritingState) -> str:
            """首次执行与恢复都读取最近一次持久化的下一阶段。"""
            return state["stage"]

        for name, node in nodes.items():
            graph_builder.add_node(name, node)
            graph_builder.add_conditional_edges(name, route_by_stage, paths)
        graph_builder.add_conditional_edges(START, route_by_stage, paths)
        return graph_builder.compile()

    async def run_task(self, task_id: str) -> WritingState:
        """执行或从失败节点恢复。跨进程互斥锁随进程退出自动释放。"""
        try:
            key = UUID(task_id).hex
        except (ValueError, AttributeError) as exc:
            raise KeyError(task_id) from exc
        state = self.get_task(key)
        lock = FileLock(self.store.directory / f"{key}.lock", timeout=0)
        try:
            lock.acquire()
        except Timeout as exc:
            raise TaskBusyError(key) from exc
        model_client = None
        try:
            state = self.get_task(key)
            if state["status"] in ("completed", "needs_review"):
                return state
            self.store.save_task({**state, "status": "running", "error": ""})
            model_client = (
                StructuredChatClient() if state["model_mode"] == "remote" else None
            )
            await self._build_graph(model_client).ainvoke(
                self.get_task(key), config={"recursion_limit": 40}
            )
        except asyncio.CancelledError:
            state = self.get_task(key)
            self.store.save_task(
                {**state, "status": "failed", "error": "执行中断，可从当前阶段继续"}
            )
            raise
        except Exception as exc:
            state = self.get_task(key)
            # SDK 异常可能携带端点或请求正文，对外只暴露故障位置及异常类型。
            error = f"{state['stage']} 阶段失败（{type(exc).__name__}），可在修复后重试"
            self.store.save_task({**state, "status": "failed", "error": error})
        finally:
            try:
                if model_client is not None:
                    await model_client.aclose()
            finally:
                lock.release()
        return self.get_task(key)
