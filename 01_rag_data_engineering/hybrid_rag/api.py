"""HybridRAG REST 入口，支持混合召回、可选重排、切分预览和配对评估。"""

import os
from pathlib import Path
from typing import Literal

from fastapi import HTTPException
from pydantic import BaseModel, Field, model_validator

# 支持实验目录内启动，以及从父目录按 Python 包启动。
if __package__:
    from .src.knowledge_base import Query, base_app, report_routes, run_query
    from .src.config import DATA, INDEX_DIR, REPORTS
    from .src.pipeline import inspect_documents, write_json
    from .src.service import HybridSnapshot
else:
    from src.knowledge_base import Query, base_app, report_routes, run_query
    from src.config import DATA, INDEX_DIR, REPORTS
    from src.pipeline import inspect_documents, write_json
    from src.service import HybridSnapshot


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
        """最终片段数不能多于候选数。"""
        if self.top_k > self.candidate_k:
            raise ValueError("最终片段数超过候选数")
        return self


class HybridQuery(Query, RetrievalOptions):
    """查询原题与所选检索通道。"""

    mode: Mode = "hybrid"


class Evaluation(RetrievalOptions):
    """一次评估中的所有模式使用同一索引和问题集。"""

    modes: list[Mode] = Field(min_length=1)
    generate: bool = False


class Chunking(BaseModel):
    """切分及重建请求共用的 token 参数。"""

    chunk_size: int = Field(512, ge=128, le=2048)
    overlap: int = Field(64, ge=0)

    @model_validator(mode="after")
    def validate_overlap(self):
        """检查边界与索引构建器相同。"""
        if self.overlap >= self.chunk_size // 2:
            raise ValueError("重叠需小于片段上限的一半")
        return self


class BuildOptions(Chunking):
    """显式调整切分或向量模型时创建新的索引版本。"""

    embedding_provider: Literal["dashscope", "openai", "glm"] | None = None
    rebuild: bool = False


def create_app(
    corpus=None, storage=None, interval=None, factory=HybridSnapshot, reports=REPORTS
):
    """安装知识库资源以及 Hybrid 特有的实验接口。"""
    corpus = Path(corpus or os.getenv("HYBRID_RAG_CORPUS") or DATA).resolve()
    app = base_app(
        "HybridRAG Knowledge Base",
        "HYBRID_RAG",
        corpus,
        storage or os.getenv("HYBRID_RAG_STORAGE") or INDEX_DIR.parent,
        interval,
        factory,
    )

    @app.post("/v1/queries")
    def query(request: HybridQuery):
        """在一个已发布版本中查询，返回可复核的排名和引用。"""
        return run_query(app.state.kb, request)

    @app.post("/v1/knowledge-base/inspection")
    def inspection(request: Chunking):
        """预览源目录里的文档与片段，无需等待嵌入或建库。"""
        try:
            return inspect_documents(corpus, **request.model_dump())
        except (OSError, ValueError) as exc:
            raise HTTPException(
                422, "源文件解析失败，请检查目录、文件和切分参数"
            ) from exc

    @app.put("/v1/knowledge-base/index-settings", status_code=202)
    def settings(request: BuildOptions):
        """安排一次按指定配置执行的构建；后续文件更新沿用已发布的索引配置。"""
        kb = app.state.kb
        options = request.model_dump()
        with kb.lock:
            old = kb.current.settings.get("index_spec", {}) if kb.current else {}
            changed = old and (
                old["chunk_size"] != request.chunk_size
                or old["overlap"] != request.overlap
                or request.embedding_provider
                not in (None, old["embedding"]["provider"])
            )
            if changed and not request.rebuild:
                raise HTTPException(409, "配置已变化，请勾选重新计算全部向量")
            kb.build_options = options
        kb.wake.set()
        return {"scheduled": True}

    @app.post("/v1/evaluations")
    def run_evaluation(request: Evaluation):
        """保存本轮评估，返回各方式汇总和报告名。"""
        snapshot = app.state.kb.snapshot()
        try:
            report = snapshot.evaluation(**request.model_dump())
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
