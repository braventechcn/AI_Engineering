"""GraphRAG 的 HTTP 入口。"""

import os

# 支持实验目录内启动，以及从父目录按 Python 包启动。
if __package__:
    from .src.knowledge_base import Query, base_app, report_routes, run_query
    from .src.config import DATA, INDEX, REPORT
    from .src.service import Experiment
else:
    from src.knowledge_base import Query, base_app, report_routes, run_query
    from src.config import DATA, INDEX, REPORT
    from src.service import Experiment


def create_app(corpus=None, storage=None, interval=None, factory=Experiment):
    """装配文档资源、自动更新与双路对照查询。"""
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
