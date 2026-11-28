import unittest
from unittest.mock import Mock

from llama_index.core.schema import TextNode
from src.retrieval import DashScopeReranker
from src.retrieval import RetrievalHit, HybridRetriever


class RerankTests(unittest.TestCase):
    def test_service_index_maps_to_fused_pool_before_top_k(self):
        """检查重排返回的位置映射到完整融合候选池。"""
        nodes = [RetrievalHit(TextNode(text=str(i), id_=str(i)), 3-i) for i in range(3)]
        retriever = HybridRetriever.__new__(HybridRetriever)
        retriever.dense = Mock(return_value=nodes)
        retriever.sparse = Mock(return_value=nodes)
        retriever.reranker = Mock()
        retriever.reranker.rank.return_value = [(2, .95)]
        result = retriever.retrieve('问题', 'hybrid_rerank', 1, 3)
        retriever.reranker.rank.assert_called_once_with('问题', ['0','1','2'], 1)
        self.assertEqual(result[0].node.node_id, '2')
        self.assertEqual(result[0].routes['candidate']['rank'], 3)

    def test_duplicate_service_indices_rejected(self):
        """验证重排服务返回重复位置时报告错误。"""
        service = DashScopeReranker.__new__(DashScopeReranker)
        service.client = Mock()
        service.model = 'test'
        service.client.post.return_value = {'results': [{'index': 0, 'relevance_score': .9}]*2}
        with self.assertRaises(ValueError):
            service.rank('问题', ['一', '二'], 2)
