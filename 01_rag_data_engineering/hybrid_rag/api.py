"""
HybridRAG REST 入口，支持混合召回、可选重排、切分预览和配对评估
"""

import os
from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, field_validator, model_validator

# 支持实验目录内启动，以及从父目录按 Python 包启动。
if __package__:
    from .src.knowledge_base import (
        IndexNotReadyError,
        IndexSettingsConflictError,
        KnowledgeBase,
    )
    from .src.loaders import FILE_LOADERS
    from .src.config import DATA, INDEX_DIR, REPORTS
    from .src.pipeline import Pipeline
    from .src.utils import write_json
    from .src.service import HybridQAService
    from .src.evaluation import evaluate_service
else:
    from src.knowledge_base import (
        IndexNotReadyError,
        IndexSettingsConflictError,
        KnowledgeBase,
    )
    from src.loaders import FILE_LOADERS
    from src.config import DATA, INDEX_DIR, REPORTS
    from src.pipeline import Pipeline
    from src.utils import write_json
    from src.service import HybridQAService
    from src.evaluation import evaluate_service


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


Mode = Literal["vector", "bm25", "hybrid", "vector_rerank", "hybrid_rerank"]
Provider = Literal["dashscope", "openai", "glm", "deepseek"]


class RetrievalOptions(BaseModel):
    """控制候选数量、交给生成器的证据及回答渠道。"""

    top_k: int = Field(5, ge=1, le=100)
    candidate_k: int = Field(20, ge=1, le=100)
    context_budget: int = Field(4096, ge=64, le=16384)
    generate: bool = True
    llm_provider: Provider | None = None

    @model_validator(mode="after")
    def validate_ranks(self):
        """
        最终片段数不能多于候选数

        Description:
            top_k 大于 candidate_k 时由 Pydantic 报告输入错误

        Returns:
            验证通过的请求对象
        """
        if self.top_k > self.candidate_k:
            raise ValueError("最终片段数超过候选数")
        return self


class HybridQueryRequest(RetrievalOptions):
    """查询原题与所选检索通道。"""

    question: str = Field(min_length=1)

    mode: Mode = "hybrid"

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


class EvaluationRequest(RetrievalOptions):
    """一次评估中的所有模式使用同一索引和问题集。"""

    modes: list[Mode] = Field(min_length=1)
    generate: bool = False


class ChunkingOptions(BaseModel):
    """切分及重建请求共用的 token 参数。"""

    chunk_size: int = Field(512, ge=128, le=2048)
    overlap: int = Field(64, ge=0)

    @model_validator(mode="after")
    def validate_overlap(self):
        """
        校验 overlap 小于 chunk_size 整除 2 的结果，与建库时使用同一上限

        Returns:
            验证通过的切分配置
        """
        if self.overlap >= self.chunk_size // 2:
            raise ValueError("重叠需小于片段上限的一半")
        return self


class IndexSettingsRequest(ChunkingOptions):
    """显式调整切分或向量模型时创建新的索引版本。"""

    embedding_provider: Literal["dashscope", "openai", "glm"] | None = None
    rebuild: bool = False


def create_app(
    corpus=None,
    storage=None,
    interval=None,
    factory=HybridQAService.from_corpus,
    reports=REPORTS,
):
    """
    安装知识库资源以及 Hybrid 特有的实验接口

    Params:
        corpus: 知识库的源文件目录
        storage: 保存知识库索引的父目录
        interval: 相邻两次后台检查之间的秒数
        factory: 用语料和存储目录构建问答服务的可调用对象
        reports: 保存和读取评估报告的目录

    Returns:
        挂载知识库、查询及评估接口的 FastAPI 应用
    """
    corpus = Path(corpus or os.getenv("HYBRID_RAG_CORPUS") or DATA).resolve()
    storage = Path(
        storage or os.getenv("HYBRID_RAG_STORAGE") or INDEX_DIR.parent
    ).resolve()
    pipeline = Pipeline(corpus, storage / "knowledge_base")
    poll = float(
        interval if interval is not None else os.getenv("HYBRID_RAG_POLL_SECONDS", "5")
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

    app = FastAPI(title="HybridRAG Knowledge Base", version="1.0", lifespan=lifespan)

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
        # Step 1  在目标文件旁接收完整内容，临时文件在语料枚举时会被跳过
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
                # Step 2  仅创建模式先验证可解析性并检查重名，允许覆盖时原子替换目标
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
        # Step 3  发布文件后唤醒后台线程，索引就绪状态由知识库接口报告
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
    def query(request: HybridQueryRequest):
        """
        在一个已发布版本中查询，返回可复核的排名和引用

        Params:
            request: 包含问题、检索模式与证据预算的 HybridQueryRequest

        Returns:
            包含 revision、question 和 outputs 的查询响应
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

    @app.post("/v1/knowledge-base/inspection")
    def inspection(request: ChunkingOptions):
        """
        预览源目录里的文档与片段，无需等待嵌入或建库

        Params:
            request: 预览使用的 chunk_size 和 overlap

        Returns:
            当前语料的 summary、documents 和 nodes
        """
        try:
            return pipeline.inspect_documents(**request.model_dump())
        except (OSError, ValueError) as exc:
            raise HTTPException(
                422, "源文件解析失败，请检查目录、文件和切分参数"
            ) from exc

    @app.put("/v1/knowledge-base/index-settings", status_code=202)
    def settings(request: IndexSettingsRequest):
        """
        安排一次按指定配置执行的构建，后续文件更新沿用已发布的索引配置

        Params:
            request: 待应用的切分参数、向量渠道和 rebuild 标志

        Returns:
            表示配置请求已排队的响应
        """
        try:
            app.state.kb.update_index_settings(**request.model_dump())
        except IndexSettingsConflictError as exc:
            raise HTTPException(409, str(exc)) from exc
        return {"scheduled": True}

    @app.post("/v1/evaluations")
    def run_evaluation(request: EvaluationRequest):
        """
        保存本轮评估，返回各方式汇总和报告名

        Params:
            request: 待比较的检索模式、候选数量、证据预算及回答选项

        Returns:
            指标汇总、索引版本和写入的报告名
        """
        service = active_query_service(app.state.kb)
        try:
            report = evaluate_service(service, **request.model_dump())
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(
                422, "请检查评估集与当前语料、模型配置是否匹配"
            ) from exc
        except Exception as exc:
            raise HTTPException(502, "检索或模型服务未完成评估") from exc
        dest = Path(reports) / "evaluation" / "ui_evaluation.json"
        write_json(dest, report)
        return {
            "summary": report["summary"],
            "revision": report["revision"],
            "report": dest.name,
        }

    report_routes(
        app,
        Path(reports) / "evaluation",
        ("ui_evaluation.json", "window_evaluation.json", "rerank_comparison.json"),
    )
    return app


app = create_app()
