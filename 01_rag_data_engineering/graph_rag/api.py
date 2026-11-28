"""GraphRAG 的 HTTP 入口。"""

import os
from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, field_validator

# 支持实验目录内启动，以及从父目录按 Python 包启动。
if __package__:
    from .src.knowledge_base import IndexNotReadyError, KnowledgeBase
    from .src.loaders import FILE_LOADERS
    from .src.config import DATA, INDEX, REPORT
    from .src.service import GraphQAService
else:
    from src.knowledge_base import IndexNotReadyError, KnowledgeBase
    from src.loaders import FILE_LOADERS
    from src.config import DATA, INDEX, REPORT
    from src.service import GraphQAService


class GraphQueryRequest(BaseModel):
    """带有非空问题校验的查询请求。"""

    question: str = Field(min_length=1)

    @field_validator("question")
    @classmethod
    def nonblank(cls, text):
        """排除只有空白的问题。"""
        if not text.strip():
            raise ValueError("问题不能为空")
        return text.strip()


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
        path.suffix.lower() not in FILE_LOADERS
        or path.resolve() != path
        or not path.is_relative_to(root)
    ):
        raise HTTPException(400, "文档格式或位置不受支持")
    return path


def active_query_service(kb):
    """取得本次请求使用的问答服务，将索引未就绪映射为 HTTP 503。"""
    try:
        return kb.get_query_service()
    except IndexNotReadyError as exc:
        raise HTTPException(503, str(exc)) from exc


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


def create_app(
    corpus=None, storage=None, interval=None, factory=GraphQAService.from_corpus
):
    """装配文档资源、自动更新与双路对照查询。"""
    corpus = Path(corpus or os.getenv("GRAPH_RAG_CORPUS") or DATA / "corpus").resolve()
    storage = Path(storage or os.getenv("GRAPH_RAG_STORAGE") or INDEX.parent).resolve()
    poll = float(
        interval if interval is not None else os.getenv("GRAPH_RAG_POLL_SECONDS", "5")
    )
    if not 0.05 <= poll <= 3600:
        raise ValueError("轮询间隔应在 0.05 至 3600 秒之间")

    @asynccontextmanager
    async def lifespan(app):
        """服务启动时监听语料，退出时等待后台任务结束。"""
        kb = KnowledgeBase(corpus, storage, poll, factory)
        app.state.kb = kb
        kb.start()
        try:
            yield
        finally:
            kb.close()

    app = FastAPI(title="GraphRAG Knowledge Base", version="1.0", lifespan=lifespan)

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
        app.state.kb.request_reindex()
        return {"scheduled": True}

    @app.get("/v1/documents")
    def documents():
        """列出已发布索引中的源文档。"""
        return {"documents": app.state.kb.list_documents()}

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
                        FILE_LOADERS[path.suffix.lower()].load_data(temp)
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
        app.state.kb.request_reindex()
        return {"document": name, "scheduled": True}

    @app.delete("/v1/documents/{name:path}", status_code=202)
    def delete_document(name: str):
        """移除指定源文档，并安排更新图和文本索引。"""
        path = document_path(corpus, name)
        try:
            path.unlink()
        except FileNotFoundError as exc:
            raise HTTPException(404, "文档不存在") from exc
        app.state.kb.request_reindex()
        return {"document": name, "scheduled": True}

    @app.post("/v1/queries")
    def query(request: GraphQueryRequest):
        """返回混合组和图组的排名、关系路径和生成证据。"""
        service = active_query_service(app.state.kb)
        try:
            outputs = service.query(**request.model_dump())
        except Exception as exc:
            raise HTTPException(
                502, "检索或模型调用失败，请检查服务端模型配置及可用额度"
            ) from exc
        return dict(
            revision=service.settings["index_revision"],
            question=request.question,
            outputs=outputs,
        )

    report_routes(app, REPORT.parent, (REPORT.name,))
    return app


app = create_app()
