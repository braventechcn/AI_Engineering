"""BM25、向量与 RRF 检索；分别保留原始分数与融合分数以便比较。"""

import logging
import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

from openai import OpenAI
from dotenv import load_dotenv

import jieba
import numpy as np
from rank_bm25 import BM25Okapi
from llama_index.core import StorageContext, load_index_from_storage
from llama_index.core.schema import QueryBundle, TextNode

from .config import DEFAULTS, PROJECT
from .loaders import fingerprints
from .pipeline import read_index_version, validate_vectors

jieba.setLogLevel(logging.ERROR)
STOPWORDS = {"的", "了", "吗", "呢", "我", "你", "它", "请", "一下", "一个", "怎么", "如何", "可以", "是否"}


def tokenize(text):
    """将中文文本切为 BM25 搜索词，排除停用词和纯标点。"""
    return [t for t in jieba.cut_for_search(text.lower())
            if re.search(r"[\w\u4e00-\u9fff]", t) and t not in STOPWORDS]


@dataclass
class RetrievalHit:
    """检索命中的文本片段、得分，以及召回或重排的来源。"""

    node: TextNode
    score: float
    routes: dict = field(default_factory=dict)

    def record(self):
        """将命中片段、来源及各通道排名转换为可序列化的查询记录。"""
        return {"node_id": self.node.node_id, "text": self.node.text, "score": self.score,
                "metadata": self.node.metadata, "routes": self.routes}


def reciprocal_rank_fusion(rankings, top_k, k=60):
    """按各通道内的名次计算 RRF，以节点 ID 去重并返回前 top_k 项。"""
    if k <= 0 or top_k < 1:
        raise ValueError("RRF k 和 top_k 必须为正数")
    fused = {}
    for route, hits in rankings.items():
        seen = set()
        for rank, hit in enumerate(hits, 1):
            identity = hit.node.node_id
            if identity in seen:
                continue
            seen.add(identity)
            item = fused.setdefault(identity, RetrievalHit(hit.node, 0.0, {}))
            item.score += 1 / (k + rank)
            item.routes[route] = {"rank": rank, "score": hit.score}
    # 同分时按稳定 ID 排序，避免依赖字典或文件系统遍历顺序。
    return sorted(fused.values(), key=lambda h: (-h.score, h.node.node_id))[:top_k]


MODES = ('vector', 'bm25', 'hybrid', 'vector_rerank', 'hybrid_rerank')


class DashScopeReranker:
    """调用 DashScope 重排模型为候选片段重新打分。"""

    def __init__(self):
        """验证 DashScope 重排配置，并创建带重试和超时的客户端。"""
        load_dotenv(PROJECT / '.env', override=False)
        key = os.getenv('DASHSCOPE_API_KEY')
        if not key:
            raise ValueError('请配置 DASHSCOPE_API_KEY')
        base = urlsplit(os.getenv('DASHSCOPE_BASE_URL') or DEFAULTS['dashscope'][0])
        self.model = os.getenv('DASHSCOPE_RERANK_MODEL') or 'qwen3-rerank'
        url = f'{base.scheme}://{base.netloc}/compatible-api/v1'
        self.client = OpenAI(api_key=key, base_url=url, timeout=45, max_retries=2)

    def rank(self, question, documents, limit):
        """按重排模型分数返回候选的原始位置和得分，拒绝重复或越界的位置。"""
        count = min(limit, len(documents))
        if not count:
            return []
        response = self.client.post('/reranks', cast_to=object, body={
            'model': self.model, 'query': question, 'documents': documents, 'top_n': count,
        })
        try:
            rows = [(r['index'], float(r['relevance_score'])) for r in response['results']]
            if (len(rows) != count or len({i for i, _ in rows}) != count or
                    any(type(i) is not int or not 0 <= i < len(documents) or not math.isfinite(s)
                        for i, s in rows)):
                raise ValueError()
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError('重排服务返回了无效的候选位置或分数') from exc
        return sorted(rows, key=lambda row: -row[1])


class HybridRetriever:
    """在同一索引版本上执行向量召回、BM25 检索及排名融合。"""

    def __init__(self, index_dir, data_dir, embed_model=None, embedding_identity=None, reranker=None):
        """载入并核对当前索引快照，为词项检索和延迟向量查询准备状态。"""
        self.revision, self.manifest, self.nodes = read_index_version(index_dir)
        if self.manifest['files'] != fingerprints(Path(data_dir).resolve()):
            raise ValueError("源文件已变化，索引过期；请先执行 build 更新")
        self.embedding = embed_model
        self.embedding_identity = embedding_identity
        self.reranker = reranker
        self.index = None
        self.query_vectors = {}
        self.bm25 = BM25Okapi([tokenize(n.text) for n in self.nodes])

    def dense(self, question, limit):
        """为问题生成或复用向量，在当前快照内返回相似度最高的候选。"""
        if self.embedding is None:
            raise ValueError("向量检索需要配置 Embedding 模型")
        if self.embedding_identity != self.manifest['spec']['embedding']:
            stored = self.manifest['spec']['embedding']
            raise ValueError(f"查询 Embedding 配置与建库配置不一致；索引使用 "
                             f"{stored.get('provider')} / {stored.get('model')}，请匹配配置或重建")
        if self.index is None:
            self.index = load_index_from_storage(
                StorageContext.from_defaults(persist_dir=str(self.revision / 'storage')),
                embed_model=self.embedding)
        if question not in self.query_vectors:
            vector = self.embedding.get_query_embedding(question)
            validate_vectors([vector], self.manifest['dimensions'])
            self.query_vectors[question] = vector
        query = QueryBundle(query_str=question, embedding=self.query_vectors[question])
        hits = self.index.as_retriever(similarity_top_k=limit).retrieve(query)
        return [RetrievalHit(h.node, float(h.score), {"vector": {"rank": i, "score": float(h.score)}})
                for i, h in enumerate(hits, 1)]

    def sparse(self, question, limit):
        """对问题分词并使用 BM25 排序，返回词项得分为正的候选。"""
        scores = self.bm25.get_scores(tokenize(question))
        order = sorted(range(len(scores)), key=lambda i: (-scores[i], self.nodes[i].node_id))
        selected = [i for i in order if np.isfinite(scores[i]) and scores[i] > 0][:limit]
        return [RetrievalHit(self.nodes[i], float(scores[i]), {"bm25": {"rank": rank, "score": float(scores[i])}})
                for rank, i in enumerate(selected, 1)]

    def _rank(self, question, mode='hybrid', top_k=5, candidate_k=20):
        """按指定模式召回候选，可先融合或重排，再截取最终的 top_k 个片段。"""
        if not question.strip():
            raise ValueError("问题不能为空")
        if mode not in MODES or not 1 <= top_k <= candidate_k <= 100:
            raise ValueError("检索模式不正确，或不满足 1 <= top_k <= candidate_k <= 100")
        base = mode.removesuffix('_rerank')
        if base == 'bm25':
            return self.sparse(question, candidate_k)[:top_k]
        pool = self.dense(question, candidate_k)
        if base == 'hybrid':
            pool = reciprocal_rank_fusion({'vector': pool, 'bm25': self.sparse(question, candidate_k)}, candidate_k)
        if mode == base:
            return pool[:top_k]
        if self.reranker is None:
            raise ValueError('当前模式需要配置重排服务')
        ranking = self.reranker.rank(question, [h.node.text for h in pool], top_k)
        hits = []
        for rank, (position, score) in enumerate(ranking, 1):
            original = pool[position]
            routes = {**original.routes, 'candidate': {'rank': position + 1, 'score': original.score},
                      'rerank': {'rank': rank, 'score': score}}
            hits.append(RetrievalHit(original.node, score, routes))
        return hits


    def retrieve(self, question, mode='hybrid', top_k=5, candidate_k=20):
        """返回已排序的命中，必要时附上相邻正文并保留原始命中位置与得分。"""
        hits = self._rank(question, mode, top_k, candidate_k)
        result = []
        for hit in hits:
            window = hit.node.metadata.get('window')
            if window is None:
                result.append(hit)
                continue
            # 排名和分数属于命中的原片段，回答所见正文扩展到同一局部窗口。
            meta = dict(hit.node.metadata)
            del meta['window']
            meta.update(matched_locator=meta['locator'], matched_text=hit.node.text,
                        locator=window['locator'], section=window['section'], unit_ids=window['unit_ids'])
            node = hit.node.model_copy(update={'text': window['text'], 'metadata': meta})
            result.append(RetrievalHit(node, hit.score, hit.routes))
        return result
