"""写作任务的 HTTP 接口。任务产物由 WritingWorkflow 持久化。"""

import asyncio
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from src.workflow import WritingWorkflow

ROOT = Path(__file__).resolve().parent
logger = logging.getLogger(__name__)


class WritingRequest(BaseModel):
    """用户的写作要求，原文保留在任务记录中。"""

    topic: str = Field(min_length=1, max_length=2000)

    @field_validator("topic")
    @classmethod
    def validate_topic(cls, value: str) -> str:
        """拒绝空白主题。"""
        if not value.strip():
            raise ValueError("请输入文章主题")
        return value.strip()


def create_app(
    storage: str | Path | None = None,
    mcp_url: str | None = None,
    model_mode: str | None = None,
    workflow: WritingWorkflow | None = None,
) -> FastAPI:
    """在应用生命周期内管理后台任务与两条并发执行通道。"""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        """启动工作流与并发控制，关闭服务时等待后台任务取消。"""
        app.state.workflow = workflow or WritingWorkflow(
            storage=Path(storage or os.getenv("WRITING_STORAGE") or ROOT / "storage"),
            mcp_url=mcp_url
            or os.getenv("RESEARCH_MCP_URL", "http://127.0.0.1:8532/mcp"),
            model_mode=model_mode or os.getenv("WRITING_MODEL_MODE", "local"),
        )
        app.state.jobs = {}
        app.state.slots = asyncio.Semaphore(2)
        try:
            yield
        finally:
            jobs = list(app.state.jobs.values())
            for job in jobs:
                job.cancel()
            await asyncio.gather(*jobs, return_exceptions=True)

    app = FastAPI(title="Multi-agent writing service", lifespan=lifespan)

    def get_task_or_404(task_id: str):
        """找不到记录时使用 HTTP 404。"""
        try:
            return app.state.workflow.get_task(task_id)
        except KeyError as exc:
            raise HTTPException(404, "写作任务不存在") from exc

    def schedule_task(task_id: str):
        """同一进程每个任务同时最多运行一次；工作流另有跨进程保护。"""
        if task_id in app.state.jobs:
            raise HTTPException(409, "任务已经在运行")

        async def run_scheduled_task() -> None:
            """取得并发名额后执行任务，结束时释放任务 ID。"""
            try:
                async with app.state.slots:
                    await app.state.workflow.run_task(task_id)
            except Exception as exc:
                logger.error(
                    "Writing task %s stopped (%s)", task_id, type(exc).__name__
                )
            finally:
                app.state.jobs.pop(task_id, None)

        app.state.jobs[task_id] = asyncio.create_task(run_scheduled_task())

    @app.get("/health")
    async def health():
        """报告 HTTP 服务存活状态。"""
        return {"status": "ok"}

    @app.post("/v1/tasks", status_code=202, name="create")
    async def create_task(request: WritingRequest):
        """持久化主题并在后台开始研究。"""
        task = app.state.workflow.create_task(request.topic)
        schedule_task(task["id"])
        return task

    @app.get("/v1/tasks", name="tasks")
    async def list_tasks():
        """列出已有的写作任务。"""
        return {"tasks": app.state.workflow.list_tasks()}

    @app.get("/v1/tasks/{task_id}", name="task")
    async def get_task(task_id: str):
        """返回当前进度、证据、审核意见和文章。"""
        return get_task_or_404(task_id)

    @app.post("/v1/tasks/{task_id}/resume", status_code=202, name="resume")
    async def resume_task(task_id: str):
        """从持久化进度恢复失败或因服务中断而停止的任务。"""
        record = get_task_or_404(task_id)
        if record["status"] in ("completed", "needs_review"):
            raise HTTPException(409, "任务已结束")
        schedule_task(task_id)
        return record

    return app


app = create_app()
