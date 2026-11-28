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
from .pipeline import read_snapshot, token_count, validate_vectors

jieba.setLogLevel(logging.ERROR)
STOPWORDS = {"的", "了", "吗", "呢", "我", "你", "它", "请", "一下", "一个", "怎么", "如何", "可以", "是否"}


def tokenize(text):
    """将中文文本切为 BM25 搜索词，排除停用词和纯标点。"""
    return [t for t in jieba.cut_for_search(text.lower())
            if re.search(r"[\w\u4e00-\u9fff]", t) and t not in STOPWORDS]


@dataclass
class Hit:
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
            item = fused.setdefault(identity, Hit(hit.node, 0.0, {}))
            item.score += 1 / (k + rank)
            item.routes[route] = {"rank": rank, "score": hit.score}
    # 同分时按稳定 ID 排序，避免依赖字典或文件系统遍历顺序。
    return sorted(fused.values(), key=lambda h: (-h.score, h.node.node_id))[:top_k]


class Retriever:
    def __init__(self, index_dir, data_dir, embed_model=None, embedding_identity=None):
        """载入并核对当前索引快照，为词项检索和延迟向量查询准备状态。"""
        self.revision, self.manifest, self.nodes = read_snapshot(index_dir)
        if self.manifest['files'] != fingerprints(Path(data_dir).resolve()):
            raise ValueError("源文件已变化，索引过期；请先执行 build 更新")
        self.embedding = embed_model
        self.embedding_identity = embedding_identity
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
        return [Hit(h.node, float(h.score), {"vector": {"rank": i, "score": float(h.score)}})
                for i, h in enumerate(hits, 1)]

    def sparse(self, question, limit):
        """对问题分词并使用 BM25 排序，返回词项得分为正的候选。"""
        scores = self.bm25.get_scores(tokenize(question))
        order = sorted(range(len(scores)), key=lambda i: (-scores[i], self.nodes[i].node_id))
        selected = [i for i in order if np.isfinite(scores[i]) and scores[i] > 0][:limit]
        return [Hit(self.nodes[i], float(scores[i]), {"bm25": {"rank": rank, "score": float(scores[i])}})
                for rank, i in enumerate(selected, 1)]

    def retrieve(self, question, limit=20):
        """按 RRF 融合两路排名，再为命中片段补充相邻正文。"""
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
            result.append(Hit(node, hit.score, hit.routes))
        return result


def pack_evidence(hits, budget=4096):
    """按排名去重并装入完整片段，返回编号证据文本和编号对应的命中列表。"""
    if budget < 64:
        raise ValueError("证据预算不能小于 64 tokens")
    selected, blocks, seen, used = [], [], set(), 0
    for hit in hits:
        # 来源相同的重复正文只放入一次；不同来源的同文保留其独立溯源。
        key = (hit.node.metadata['source'], hit.node.text)
        if key in seen:
            continue
        m = hit.node.metadata
        block = f"[{len(selected) + 1}] {m['source']} | {m['locator']}\n{hit.node.text}"
        cost = token_count(block + '\n\n')
        if used + cost > budget:
            continue
        used += cost
        seen.add(key)
        selected.append(hit)
        blocks.append(block)
    return '\n\n'.join(blocks), selected
