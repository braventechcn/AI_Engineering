"""GraphRAG 的 HTTP 入口。"""

import os
from rag_shared.api import Query, base_app, report_routes, run_query
from .src.config import DATA, INDEX, REPORT
from .src.service import Experiment


def create_app(corpus=None, storage=None, interval=None, factory=Experiment):
    """装配共享的文档资源、自动更新与双路对照查询。"""
    app = base_app(
        "GraphRAG Knowledge Base",
        "GRAPH_RAG",
        corpus or os.getenv("GRAPH_RAG_CORPUS") or DATA / "corpus",
        storage or os.getenv("GRAPH_RAG_STORAGE") or INDEX.parent,
        interval,
        factory,
    )

    @app.post("/v1/queries")
    def query(request: Query):
        """返回混合组和图组的排名、关系路径和生成证据。"""
        return run_query(app.state.kb, request)

    report_routes(app, REPORT.parent, (REPORT.name,))
    return app


app = create_app()
