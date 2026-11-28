"""HybridRAG 在线快照，共用命令行的解析、索引、检索、回答和评估流程。"""

import json
from copy import copy
from threading import Lock

from .config import EXPERIMENT, make_embedding, make_llm, model_config
from .evaluation import evaluate, read_cases
from .pipeline import build_index, current_revision
from .retrieval import DashScopeReranker, Retriever, answer


class HybridSnapshot:
    """一次发布对应一个索引版本，并按查询选择检索方式和回答渠道。"""

    def __init__(
        self,
        corpus,
        storage,
        chunk_size=None,
        overlap=None,
        embedding_provider=None,
        rebuild=False,
    ):
        """启动与自动更新沿用上次发布的切分与向量渠道；显式更改配置时重建。"""
        index = storage / "knowledge_base"
        spec = {}
        if (index / "CURRENT").exists():
            try:
                manifest = current_revision(index) / "manifest.json"
                spec = json.loads(manifest.read_text())["spec"]
            except (ValueError, OSError, KeyError):
                if not rebuild:
                    raise

        config = model_config(
            embedding=True,
            provider=embedding_provider or spec.get("embedding", {}).get("provider"),
        )
        size = spec.get("chunk_size", 512) if chunk_size is None else chunk_size
        padding = spec.get("overlap", 64) if overlap is None else overlap
        embedding = make_embedding(config)
        build_index(corpus, index, embedding, config.identity, size, padding, rebuild)
        self.retriever = Retriever(index, corpus, embedding, config.identity)
        self.lock = Lock()
        self.settings = dict(
            index_revision=self.retriever.manifest["revision"],
            nodes=len(self.retriever.nodes),
            index_spec=self.retriever.manifest["spec"],
        )

    def query(
        self,
        question,
        mode="hybrid",
        top_k=5,
        candidate_k=20,
        context_budget=4096,
        generate=True,
        llm_provider=None,
    ):
        """保留各通道排名，可仅检索或生成带片段引用的回答。"""
        with self.lock:
            if mode.endswith("_rerank") and self.retriever.reranker is None:
                self.retriever.reranker = DashScopeReranker()
            hits = self.retriever.retrieve(question, mode, top_k, candidate_k)
            cache = self.retriever.query_vectors
            if len(cache) > 512:
                del cache[next(iter(cache))]
        output = {"mode": mode, "hits": [h.record() for h in hits]}
        if generate:
            llm = make_llm(model_config(provider=llm_provider))
            output["generation"] = answer(llm, question, hits, context_budget)
        return output

    def evaluation(
        self, modes, top_k, candidate_k, context_budget, generate, llm_provider
    ):
        """用固定题集评估同一快照；为本次任务单独保存查询向量和重排客户端。"""
        with self.lock:
            retriever = copy(self.retriever)
        retriever.query_vectors = {}
        retriever.reranker = (
            DashScopeReranker() if any(m.endswith("_rerank") for m in modes) else None
        )
        cases = read_cases(
            EXPERIMENT / "evaluation" / "questions.jsonl", retriever.nodes
        )
        config = model_config(provider=llm_provider) if generate else None
        report = evaluate(
            retriever,
            cases,
            list(dict.fromkeys(modes)),
            top_k,
            candidate_k,
            make_llm(config) if config else None,
            context_budget,
            config.identity if config else None,
        )
        report["rerank_model"] = (
            retriever.reranker.model if retriever.reranker else None
        )
        return report
