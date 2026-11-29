"""BM25、向量与 RRF 检索；分别保留原始分数与融合分数以便比较。"""

import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

from openai import OpenAI
from dotenv import load_dotenv

import numpy as np
from rank_bm25 import BM25Okapi
from llama_index.core import StorageContext, load_index_from_storage
from llama_index.core.schema import QueryBundle, TextNode

from .config import DEFAULTS, PROJECT
from .loaders import fingerprints
from .pipeline import Pipeline
from .utils import tokenize, validate_vectors


@dataclass
class RetrievalHit:
    """一次命中的节点与排名依据，score 来自最后一次排序，routes 保存各通道的名次及原始分数"""

    node: TextNode
    score: float
    routes: dict = field(default_factory=dict)

    def record(self):
        """
        将命中片段、来源及各通道排名转换为可序列化的查询记录

        Returns:
            包含 node_id、text、score、metadata 和 routes 的字典
        """
        return {"node_id": self.node.node_id, "text": self.node.text, "score": self.score,
                "metadata": self.node.metadata, "routes": self.routes}


def reciprocal_rank_fusion(rankings, top_k, k=60):
    """
    按各通道内的名次计算 RRF，以节点 ID 去重并返回前 top_k 项

    Params:
        rankings: 通道名到有序候选列表的映射
        top_k: 最终返回的片段数量上限
        k: RRF 的平滑常数，默认 60

    Description:
        每条通道内同一节点只计一次，每次贡献 1 / (k + rank)，名次从 1 开始

    Returns:
        按融合分降序排列的命中，routes 保留每条通道的名次和原始分数
    """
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
        """验证 DashScope 重排配置，并创建带重试和超时的客户端"""
        load_dotenv(PROJECT / '.env', override=False)
        key = os.getenv('DASHSCOPE_API_KEY')
        if not key:
            raise ValueError('请配置 DASHSCOPE_API_KEY')
        base = urlsplit(os.getenv('DASHSCOPE_BASE_URL') or DEFAULTS['dashscope'][0])
        self.model = os.getenv('DASHSCOPE_RERANK_MODEL') or 'qwen3-rerank'
        url = f'{base.scheme}://{base.netloc}/compatible-api/v1'
        self.client = OpenAI(api_key=key, base_url=url, timeout=45, max_retries=2)

    def rank(self, question, documents, limit):
        """
        按重排模型分数返回候选的原始位置和得分，拒绝重复或越界的位置

        Params:
            question: 用户输入的原始问题
            documents: 候选节点正文，列表下标用于找回原始命中
            limit: 此轮要返回的候选数上限

        Description:
            服务返回的是候选下标，读取下标前校验数量、范围、唯一性和分数

        Returns:
            按相关性排列的 (原候选下标, 分数) 列表，下标从 0 开始
        """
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
    """
    在同一索引版本上召回节点，可按通道直接排序、融合两路名次或调用重排模型

    初始化时根据节点正文建立 BM25 词项索引，首次向量查询时再加载持久化向量索引
    retrieve 返回的每条命中都带有排名依据，带 window 的节点还会展开同组正文
    """

    def __init__(self, index_dir, data_dir, embed_model=None, embedding_identity=None, reranker=None):
        """
        载入并核对当前索引快照，为词项检索和延迟向量查询准备状态

        Params:
            index_dir: 含 CURRENT 和各版本数据的索引目录
            data_dir: 索引对应的源文件目录
            embed_model: 用于将查询文本编码为向量的客户端
            embedding_identity: 与建库清单比较的向量模型标识
            reranker: 按问题与候选正文重新打分的客户端
        """
        self.revision, self.manifest, self.nodes = Pipeline(data_dir, index_dir).read_index_version()
        if self.manifest['files'] != fingerprints(Path(data_dir).resolve()):
            raise ValueError("源文件已变化，索引过期；请先执行 build 更新")
        self.embedding = embed_model
        self.embedding_identity = embedding_identity
        self.reranker = reranker
        self.index = None
        self.query_vectors = {}
        self.bm25 = BM25Okapi([tokenize(n.text) for n in self.nodes])

    def dense(self, question, limit):
        """
        为问题生成或复用向量，在当前快照内返回相似度最高的候选

        Params:
            question: 用户输入的原始问题
            limit: 此轮要返回的候选数上限

        Description:
            根据 manifest 核对向量模型，同一个问题可以复用当前检索器中的查询向量

        Returns:
            按向量相似度排列的命中，每条记录带 vector 通道名次
        """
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
        """
        对问题分词并使用 BM25 排序，返回词项得分为正的候选

        Params:
            question: 用户输入的原始问题
            limit: 此轮要返回的候选数上限

        Returns:
            BM25 分数大于零的命中列表，可能少于 limit 条
        """
        scores = self.bm25.get_scores(tokenize(question))
        order = sorted(range(len(scores)), key=lambda i: (-scores[i], self.nodes[i].node_id))
        selected = [i for i in order if np.isfinite(scores[i]) and scores[i] > 0][:limit]
        return [RetrievalHit(self.nodes[i], float(scores[i]), {"bm25": {"rank": rank, "score": float(scores[i])}})
                for rank, i in enumerate(selected, 1)]

    def _rank(self, question, mode='hybrid', top_k=5, candidate_k=20):
        """
        按指定模式召回候选，可先融合或重排，再截取最终的 top_k 个片段

        Params:
            question: 用户输入的原始问题
            mode: 检索方式，带 _rerank 后缀时增加模型重排
            top_k: 最终返回的片段数量上限
            candidate_k: 每条召回通道的候选数量上限，至少为 top_k

        Returns:
            至多 top_k 条命中，分数对应所选模式的最后一次排序
        """
        if not question.strip():
            raise ValueError("问题不能为空")
        if mode not in MODES or not 1 <= top_k <= candidate_k <= 100:
            raise ValueError("检索模式不正确，或不满足 1 <= top_k <= candidate_k <= 100")
        # Step 1  确定召回通道，单通道模式直接使用该通道的排序
        base = mode.removesuffix('_rerank')
        if base == 'bm25':
            return self.sparse(question, candidate_k)[:top_k]
        pool = self.dense(question, candidate_k)
        # Step 2  对齐节点 ID，合并向量和 BM25 两路名次
        if base == 'hybrid':
            pool = reciprocal_rank_fusion({'vector': pool, 'bm25': self.sparse(question, candidate_k)}, candidate_k)
        if mode == base:
            return pool[:top_k]
        if self.reranker is None:
            raise ValueError('当前模式需要配置重排服务')
        # Step 3  仅在重排模式对候选正文评分并映射回原节点
        ranking = self.reranker.rank(question, [h.node.text for h in pool], top_k)
        hits = []
        for rank, (position, score) in enumerate(ranking, 1):
            original = pool[position]
            routes = {**original.routes, 'candidate': {'rank': position + 1, 'score': original.score},
                      'rerank': {'rank': rank, 'score': score}}
            hits.append(RetrievalHit(original.node, score, routes))
        return hits


    def retrieve(self, question, mode='hybrid', top_k=5, candidate_k=20):
        """
        返回已排序的命中，必要时附上相邻正文并保留原始命中位置与得分

        Params:
            question: 用户输入的原始问题
            mode: 检索方式，带 _rerank 后缀时增加模型重排
            top_k: 最终返回的片段数量上限
            candidate_k: 每条召回通道的候选数量上限，至少为 top_k

        Description:
            先完成排序，再从 window 取回邻节正文，得分与 routes 仍属于最初命中的节点

        Returns:
            命中列表，有窗口的正文会展开，原始匹配位置保存在 matched_locator 中
        """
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
