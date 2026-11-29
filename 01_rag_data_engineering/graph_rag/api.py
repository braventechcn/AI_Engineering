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
    """带有非空问题校验的查询请求"""

    question: str = Field(min_length=1)

    @field_validator("question")
    @classmethod
    def nonblank(cls, text):
        """
        排除只有空白的问题

        Params:
            text: 本次处理的输入文本

        Returns:
            去掉首尾空白的问题文本
        """
        if not text.strip():
            raise ValueError("问题不能为空")
        return text.strip()


def document_path(root, name):
    """
    仅允许语料根内受支持的相对文件路径，排除隐藏位置、软链接及越界路径

    Params:
        root: 要检查的根目录
        name: 语料根目录下请求的相对路径

    Returns:
        已通过路径和扩展名校验的语料文件路径
    """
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
    """
    取得本次请求使用的问答服务，将索引未就绪映射为 HTTP 503

    Params:
        kb: 维护当前可查询版本的知识库对象

    Returns:
        已发布的服务实例，无可查询版本时以 HTTP 503 响应
    """
    try:
        return kb.get_query_service()
    except IndexNotReadyError as exc:
        raise HTTPException(503, str(exc)) from exc


def report_routes(app, directory, filenames):
    """
    提供该实验的公开评估报告及版本标识，文件名由服务端限定

    Params:
        app: FastAPI 应用实例
        directory: 保存评估报告的目录
        filenames: 允许公开下载的报告文件名
    """

    @app.get("/v1/reports")
    def reports():
        """
        返回可复查的已保存报告和内容更替时间

        Returns:
            包含报告名和文件修改时间版本标识的列表，封装在 reports 字段中
        """
        return {
            "reports": [
                {"name": name, "version": (directory / name).stat().st_mtime_ns}
                for name in filenames
                if (directory / name).is_file()
            ]
        }

    @app.get("/v1/reports/{name}")
    def report(name: str):
        """
        返回一个完整评估报告

        Params:
            name: 请求的资源名称

        Returns:
            JSON 文件响应，文件不存在或未列入公开清单时返回 404
        """
        if name not in filenames or not (directory / name).is_file():
            raise HTTPException(404, "报告不存在")
        return FileResponse(directory / name, media_type="application/json")


def create_app(
    corpus=None, storage=None, interval=None, factory=GraphQAService.from_corpus
):
    """
    注册文档管理、双组问答和报告接口，在应用生命周期内管理后台更新

    Params:
        corpus: 语料根目录，可由 GRAPH_RAG_CORPUS 指定
        storage: 索引和图的存储父目录
        interval: 文件检查周期，单位为秒
        factory: 构建完整问答服务的可调用对象

    Returns:
        已注册资源和生命周期回调的 FastAPI 实例
    """
    corpus = Path(corpus or os.getenv("GRAPH_RAG_CORPUS") or DATA / "corpus").resolve()
    storage = Path(storage or os.getenv("GRAPH_RAG_STORAGE") or INDEX.parent).resolve()
    poll = float(
        interval if interval is not None else os.getenv("GRAPH_RAG_POLL_SECONDS", "5")
    )
    if not 0.05 <= poll <= 3600:
        raise ValueError("轮询间隔应在 0.05 至 3600 秒之间")

    @asynccontextmanager
    async def lifespan(app):
        """
        服务启动时监听语料，退出时等待后台任务结束

        Params:
            app: FastAPI 应用实例
        """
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
        """
        进程存活检查，知识库是否可查询由状态接口报告

        Returns:
            含 status 字段的存活响应
        """
        return {"status": "ok"}

    @app.get("/v1/knowledge-base")
    def status_info():
        """
        读取当前可用索引和后台更新状态

        Returns:
            后台状态、当前服务版本及最近检查时间
        """
        return app.state.kb.status()

    @app.post("/v1/knowledge-base/reindex", status_code=202)
    def reindex():
        """
        立即安排一次内容检查，无变化时复用已发布版本

        Returns:
            表示检查已排队的响应
        """
        app.state.kb.request_reindex()
        return {"scheduled": True}

    @app.get("/v1/documents")
    def documents():
        """
        列出已发布索引中的源文档

        Returns:
            含已发布来源路径列表的响应
        """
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
        """
        以原始文件字节创建或替换文件，写完后原子发布并通知监听器

        Params:
            name: 请求的资源名称
            request: 本次接口请求

        Returns:
            已接收的文档路径及更新调度状态
        """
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
        """
        删除指定源文件并安排知识库更新

        Params:
            name: 请求的资源名称

        Returns:
            已移除的文档路径及更新调度状态
        """
        path = document_path(corpus, name)
        try:
            path.unlink()
        except FileNotFoundError as exc:
            raise HTTPException(404, "文档不存在") from exc
        app.state.kb.request_reindex()
        return {"document": name, "scheduled": True}

    @app.post("/v1/queries")
    def query(request: GraphQueryRequest):
        """
        固定一次请求所用的文本和图版本，返回两组问答结果

        Params:
            request: 含非空 question 的 GraphQueryRequest

        Returns:
            含 revision、question 和 outputs 的响应，outputs 分别以 hybrid 和 graph 为键
        """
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
