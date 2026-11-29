"""智能客服 REST API，按会话固定运行版本，支持持久化对话及热发布。"""

import logging
import os
from collections import Counter
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock
from time import perf_counter
from uuid import uuid4

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from src.orders import OrderStore
from src.releases import NoActiveReleaseError, ReleaseError, ReleaseManager
from src.workflow import CustomerServiceWorkflow

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent if BASE.name == "02_customer_service" else BASE
LOG = logging.getLogger(__name__)


class SessionRequest(BaseModel):
    """为指定演示客户打开一条独立会话。"""

    customer_id: str = Field(default="demo-user", min_length=1, max_length=100)
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")


class MessageRequest(BaseModel):
    """客户端重发同一条消息时复用 request_id。"""

    text: str = Field(min_length=1, max_length=4000)
    request_id: str = Field(min_length=1, max_length=120)
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")


class RollbackRequest(BaseModel):
    """指定已经成功发布过的运行版本。"""

    version: str = Field(min_length=1, max_length=128)


def create_app(data_dir=None, storage=None, interval=None, clock=None) -> FastAPI:
    """创建 API。测试及独立部署可显式指定数据目录、状态目录、检查间隔和时钟。"""
    load_dotenv(ROOT / ".env", override=False)
    data_dir = Path(
        data_dir
        or os.getenv("CUSTOMER_SERVICE_DATA")
        or ROOT / "data" / "customer_service"
    )
    storage = Path(storage or os.getenv("CUSTOMER_SERVICE_STORAGE") or BASE / "storage")
    interval = float(
        interval
        if interval is not None
        else os.getenv("CUSTOMER_SERVICE_POLL_SECONDS", "2")
    )
    counts = Counter()
    metrics_lock = Lock()

    @asynccontextmanager
    async def lifespan(app):
        """初始化业务数据库和运行版本，停机时等待发布线程完成。"""
        storage.mkdir(parents=True, exist_ok=True)
        store = OrderStore(storage / "orders.sqlite3", data_dir / "orders.json")
        app.state.store = store
        app.state.workflow = CustomerServiceWorkflow(store, clock=clock)
        manager = ReleaseManager(storage, interval)
        app.state.release_manager = manager
        manager.start()
        try:
            yield
        finally:
            manager.close()

    app = FastAPI(title="智能客服", version="1.0", lifespan=lifespan)

    @app.get("/health")
    def health():
        """报告能否接受新会话；发布失败时显示降级状态及仍可用的旧版本。"""
        state = app.state.release_manager.status()
        data = {key: state[key] for key in ("serving", "active_version", "last_error")}
        data["status"] = (
            "unavailable"
            if not state["serving"]
            else "degraded"
            if state["last_error"]
            else "ok"
        )
        return JSONResponse(data, status_code=200 if data["serving"] else 503)

    @app.post("/v1/sessions", status_code=201)
    def create_session(request: SessionRequest):
        """在创建时确定用户、运行版本和会话 ID。"""
        try:
            release = app.state.release_manager.current
        except NoActiveReleaseError as exc:
            raise HTTPException(503, str(exc)) from exc
        result = app.state.workflow.create_session(
            uuid4().hex, request.customer_id, release.version
        )
        return {**result, "customer_id": request.customer_id}

    def get_session_or_404(session_id):
        """加载服务端保存的用户和会话状态。"""
        session = app.state.workflow.get_session(session_id)
        if session is None:
            raise HTTPException(404, "会话不存在")
        return session

    @app.get("/v1/sessions/{session_id}")
    def session_info(session_id: str):
        """查看当前步骤、历史消息和会话绑定版本。"""
        return get_session_or_404(session_id)

    @app.post("/v1/sessions/{session_id}/messages")
    def post_message(session_id: str, request: MessageRequest):
        """依据会话保存的客户 ID 处理单轮对话，并统计耗时和失败数。"""
        session = get_session_or_404(session_id)
        start = perf_counter()
        try:
            reply = app.state.workflow.handle_message(
                session_id,
                session["user_id"],
                request.text,
                release_manager=app.state.release_manager,
                request_id=request.request_id,
            )
        except ValueError as exc:
            with metrics_lock:
                counts["message_errors"] += 1
            raise HTTPException(422, str(exc)) from exc
        except Exception as exc:
            with metrics_lock:
                counts["message_errors"] += 1
            LOG.warning("客服处理失败：%s", type(exc).__name__)
            raise HTTPException(
                502, "本次对话处理失败，请使用同一 request_id 重试"
            ) from exc
        else:
            if reply.get("tool_result") is not None:
                with metrics_lock:
                    counts["tool_replies"] += 1
            return reply
        finally:
            with metrics_lock:
                counts["message_requests"] += 1
                counts["message_seconds"] += perf_counter() - start

    @app.get("/v1/runtime")
    def runtime_info():
        """列出可回滚的版本，返回活动版本和后台发布状态。"""
        return app.state.release_manager.status()

    @app.post("/v1/runtime/reload")
    def reload_runtime():
        """立即重新读取管理员准备的本地配置，验证成功后发布。"""
        try:
            version = app.state.release_manager.reload()
        except ReleaseError as exc:
            raise HTTPException(422, str(exc)) from exc
        return {"active_version": version}

    @app.post("/v1/runtime/rollback")
    def rollback(request: RollbackRequest):
        """使后续新会话切换到指定的已发布版本。"""
        try:
            version = app.state.release_manager.rollback(request.version)
        except KeyError as exc:
            raise HTTPException(404, "未找到已发布版本") from exc
        return {"active_version": version}

    @app.get("/v1/metrics")
    def metrics():
        """提供本进程消息吞吐、错误、累计延迟及发布结果计数。"""
        with metrics_lock:
            totals = {
                key: counts[key]
                for key in (
                    "message_requests",
                    "message_errors",
                    "tool_replies",
                    "message_seconds",
                )
            }
        status = app.state.release_manager.status()
        return dict(
            **totals,
            tools=app.state.store.tool_metrics(),
            runtime_reloads=status["reloads"],
            runtime_reload_errors=status["reload_errors"],
        )

    return app


app = create_app()
