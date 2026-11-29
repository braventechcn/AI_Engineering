"""BM25、向量与 RRF 检索；分别保留原始分数与融合分数以便比较。"""

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path


import jieba
import numpy as np
from rank_bm25 import BM25Okapi
from llama_index.core import StorageContext, load_index_from_storage
from llama_index.core.schema import QueryBundle, TextNode

from .loaders import fingerprints
from .pipeline import read_index_version, validate_vectors

jieba.setLogLevel(logging.ERROR)
STOPWORDS = {"的", "了", "吗", "呢", "我", "你", "它", "请", "一下", "一个", "怎么", "如何", "可以", "是否"}


def tokenize(text):
    """
    将节点或问题切为 BM25 搜索词，排除停用词和纯标点

    Params:
        text: 本次处理的输入文本

    Returns:
        过滤停用词和标点后的搜索词列表
    """
    return [t for t in jieba.cut_for_search(text.lower())
            if re.search(r"[\w\u4e00-\u9fff]", t) and t not in STOPWORDS]


@dataclass
class RetrievalHit:
    """一次命中的节点与选取依据，混合候选保留通道名次与分数，图扩展命中保留遍历路径"""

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


class HybridRetriever:
    """
    在同一文本索引版本上完成向量召回和 BM25 检索，用 RRF 生成两组问答共享的候选池

    初始化时根据节点正文建立 BM25 词项索引，首次向量查询时再加载持久化向量索引
    retrieve 返回的每条命中都带有排名依据，带 window 的节点还会展开同组正文
    """

    def __init__(self, index_dir, data_dir, embed_model=None, embedding_identity=None):
        """
        载入并核对当前索引快照，为词项检索和延迟向量查询准备状态

        Params:
            index_dir: 含 CURRENT 和各版本数据的索引目录
            data_dir: 索引对应的源文件目录
            embed_model: 用于将查询文本编码为向量的客户端
            embedding_identity: 与建库清单比较的向量模型标识
        """
        self.revision, self.manifest, self.nodes = read_index_version(index_dir)
        if self.manifest['files'] != fingerprints(Path(data_dir).resolve()):
            raise ValueError("源文件已变化，索引过期；请先执行 build 更新")
        self.embedding = embed_model
        self.embedding_identity = embedding_identity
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

    def retrieve(self, question, limit=20):
        """
        融合向量和 BM25 两路名次，再展开已命中节点的局部正文

        Params:
            question: 待检索的问题
            limit: 每路候选数及最终融合池上限，默认 20

        Description:
            具有 window 的命中会用相邻正文扩充上下文，matched_text 和 matched_locator 保留原始匹配

        Returns:
            排序后的 RetrievalHit 列表，routes 保留各路原始名次与分数
        """
        if not question.strip() or not 1 <= limit <= 100:
            raise ValueError("问题不能为空，候选数需在 1 到 100 之间")
        hits = reciprocal_rank_fusion(
            {"vector": self.dense(question, limit), "bm25": self.sparse(question, limit)}, limit
        )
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
