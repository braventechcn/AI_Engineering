"""两个实验共用的知识库生命周期、文档资源和版本化查询协议。"""

import os
from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Event, Lock, Thread
from time import time

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, field_validator
from hybrid_rag.src.loaders import READERS, fingerprints


class Query(BaseModel):
    """一次查询同时比较两条路径，便于使用完全相同的查询向量。"""

    question: str = Field(min_length=1)

    @field_validator("question")
    @classmethod
    def nonblank(cls, text):
        """排除只有空白的问题。"""
        if not text.strip():
            raise ValueError("问题不能为空")
        return text.strip()


class KnowledgeBase:
    """后台检查文件指纹；前台每次请求持有一个完整实验对象直到返回。"""

    def __init__(self, corpus, storage, interval, factory):
        """通过工厂与路径配置隔离在线知识库、临时验证库和基准评估。"""
        self.corpus, self.storage, self.interval = corpus, storage, interval
        self.factory = factory
        self.lock = Lock()
        self.wake, self.stop = Event(), Event()
        self.current = None
        self.files = None
        self.build_options = None
        self.state = "starting"
        self.error = None
        self.checked_at = None
        self.worker = Thread(target=self.watch, name="rag-reindex", daemon=True)

    def signature(self):
        """共享原索引的内容哈希规则，空目录是可发布的空知识库状态。"""
        try:
            return fingerprints(self.corpus)
        except ValueError as exc:
            if str(exc) == "数据目录没有受支持的源文件":
                return {}
            raise

    def refresh(self):
        """构建时继续服务旧快照，只发布与当前源文件内容吻合的完整候选版本。"""
        files = self.signature()
        with self.lock:
            self.checked_at = time()
            options = self.build_options
            if files == self.files and options is None:
                self.state = "ready" if self.current else "empty"
                self.error = None
                return
            if not files and not self.current and self.files == {}:
                return
            self.state, self.error = "indexing", None
        candidate = (
            self.factory(self.corpus, self.storage, **(options or {}))
            if files
            else None
        )
        if (
            candidate
            and candidate.retriever.manifest["files"] != files
            or self.signature() != files
        ):
            self.wake.set()
            return
        with self.lock:
            if options is not self.build_options:
                self.wake.set()
                return
            if files:
                self.build_options = None
            self.current, self.files = candidate, files
            self.state = "ready" if candidate else "empty"

    def watch(self):
        """串行合并变更通知，失败时保留可用版本，并在后续检查时重试。"""
        while not self.stop.is_set():
            self.wake.clear()
            try:
                self.refresh()
            except Exception as exc:
                # SDK 错误可能含请求详情；状态接口只返回类别。
                with self.lock:
                    self.state, self.error = "error", type(exc).__name__
            if not self.stop.is_set():
                self.wake.wait(self.interval)

    def snapshot(self):
        """捕获本次请求使用的已发布版本，后台后续替换不会改变此引用。"""
        with self.lock:
            if self.current is None:
                raise HTTPException(503, f"知识库暂不可查询（{self.state}）")
            return self.current

    def status(self):
        """报告最近一次检查以及当前可供查询的版本与条目数。"""
        with self.lock:
            settings = self.current.settings if self.current else {}
            return dict(
                state=self.state,
                serving=self.current is not None,
                revision=settings.get("index_revision"),
                documents=len(self.files or {}),
                nodes=settings.get("nodes", 0),
                index_settings=settings.get("index_spec", {}),
                edges=settings.get("edges", 0),
                last_check_unix=self.checked_at,
                poll_seconds=self.interval,
                error=self.error,
            )


def document_path(root, name):
    """仅允许语料根内受支持的相对文件路径，排除隐藏位置、软链接及越界路径。"""
    parts = name.split("/")
    if any(
        not part or part.startswith((".", "~$")) or "\\" in part or "\0" in part
        for part in parts
    ):
        raise HTTPException(400, "无效文档路径")
    path = root.joinpath(*parts)
    if (
        path.suffix.lower() not in READERS
        or path.resolve() != path
        or not path.is_relative_to(root)
    ):
        raise HTTPException(400, "文档格式或位置不受支持")
    return path


def base_app(title, prefix, corpus, storage, interval, factory):
    """创建可独立运行和集成测试的 FastAPI 应用。"""
    corpus = Path(corpus).resolve()
    storage = Path(storage).resolve()
    poll = float(
        interval if interval is not None else os.getenv(f"{prefix}_POLL_SECONDS", "5")
    )
    if not 0.05 <= poll <= 3600:
        raise ValueError("轮询间隔应在 0.05 至 3600 秒之间")

    @asynccontextmanager
    async def lifespan(app):
        """启动文件监听，关闭时唤醒后台线程并等待在途构建结束。"""
        corpus.mkdir(parents=True, exist_ok=True)
        kb = KnowledgeBase(corpus, storage, poll, factory)
        app.state.kb = kb
        kb.worker.start()
        try:
            yield
        finally:
            kb.stop.set()
            kb.wake.set()
            kb.worker.join()

    app = FastAPI(title=title, version="1.0", lifespan=lifespan)

    @app.get("/health")
    def health():
        """进程存活检查；知识库是否可查询由状态接口报告。"""
        return {"status": "ok"}

    @app.get("/v1/knowledge-base")
    def status_info():
        """返回当前索引、图、自动检查状态和版本。"""
        return app.state.kb.status()

    @app.post("/v1/knowledge-base/reindex", status_code=202)
    def reindex():
        """立即安排一次内容检查，无变化时复用已发布版本。"""
        app.state.kb.wake.set()
        return {"scheduled": True}

    @app.get("/v1/documents")
    def documents():
        """列出当前可查询快照中的源文档。"""
        kb = app.state.kb
        with kb.lock:
            return {"documents": sorted(kb.files or {})}

    @app.put(
        "/v1/documents/{name:path}",
        status_code=202,
        openapi_extra={
            "requestBody": {
                "required": True,
                "content": {
                    "application/octet-stream": {
                        "schema": {"type": "string", "format": "binary"}
                    }
                },
            }
        },
    )
    async def put_document(name: str, request: Request):
        """以原始文件字节创建或替换文件，写完后原子发布并通知监听器。"""
        path = document_path(corpus, name)
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(
            prefix=".incoming-", suffix=path.suffix, dir=path.parent, delete=False
        ) as f:
            temp = Path(f.name)
            try:
                async for chunk in request.stream():
                    f.write(chunk)
                if not f.tell():
                    raise HTTPException(422, "文档为空")
                f.close()
                if request.headers.get("if-none-match") == "*":
                    try:
                        READERS[path.suffix.lower()].load_data(temp)
                    except Exception as exc:
                        raise HTTPException(
                            422, "文档无法解析，请检查文件格式或表头"
                        ) from exc
                    try:
                        os.link(temp, path)
                    except FileExistsError as exc:
                        raise HTTPException(412, "同名文档已存在") from exc
                else:
                    os.replace(temp, path)
            finally:
                temp.unlink(missing_ok=True)
        app.state.kb.wake.set()
        return {"document": name, "scheduled": True}

    @app.delete("/v1/documents/{name:path}", status_code=202)
    def delete_document(name: str):
        """移除指定源文档，并安排更新图和文本索引。"""
        path = document_path(corpus, name)
        try:
            path.unlink()
        except FileNotFoundError as exc:
            raise HTTPException(404, "文档不存在") from exc
        app.state.kb.wake.set()
        return {"document": name, "scheduled": True}

    return app


def report_routes(app, directory, filenames):
    """提供该实验的公开评估报告及版本标识，文件名由服务端限定。"""

    @app.get("/v1/reports")
    def reports():
        """返回可复查的已保存报告和内容更替时间。"""
        return {
            "reports": [
                {"name": name, "version": (directory / name).stat().st_mtime_ns}
                for name in filenames
                if (directory / name).is_file()
            ]
        }

    @app.get("/v1/reports/{name}")
    def report(name: str):
        """返回一个完整评估报告。"""
        if name not in filenames or not (directory / name).is_file():
            raise HTTPException(404, "报告不存在")
        return FileResponse(directory / name, media_type="application/json")


def run_query(kb, request):
    """让一个查询固定使用同一完整快照，统一响应版本及错误协议。"""
    current = kb.snapshot()
    try:
        outputs = current.query(**request.model_dump())
    except Exception as exc:
        raise HTTPException(
            502, "检索或模型调用失败，请检查服务端模型配置及可用额度"
        ) from exc
    return dict(
        revision=current.settings["index_revision"],
        question=request.question,
        outputs=outputs,
    )
