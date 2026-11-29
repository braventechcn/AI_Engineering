"""验证解析契约、索引生命周期和证据约束；不调用远程模型。"""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from docx import Document as WordDocument
from llama_index.core.embeddings import MockEmbedding
from llama_index.core.schema import TextNode

from src.config import DATA, EXPERIMENT, ModelConfig
from src.evaluation import matches, read_cases, retrieval_metrics
from src.loaders import DirectoryLoader, table_records
from src.pipeline import Pipeline
from src.utils import token_count
from src.retrieval import RetrievalHit, HybridRetriever, reciprocal_rank_fusion
from src.service import answer, pack_evidence, parse_answer


class CountingEmbedding(MockEmbedding):
    calls: int = 0
    fail: bool = False

    def _get_text_embedding(self, text):
        """统计测试向量调用次数，并按设定模拟服务异常。"""
        self.calls += 1
        if self.fail:
            raise RuntimeError('simulated service outage')
        return super()._get_text_embedding(text)


IDENTITY = {'provider': 'test', 'model': 'fixed-8d', 'endpoint_hash': 'local'}


class LoaderTests(unittest.TestCase):
    @unittest.skipUnless(DATA.is_dir() and any(DATA.iterdir()), "需要本地小艺实验语料")
    def test_all_real_formats_and_pdf_table_associations(self):
        """检查真实语料中 PDF 表格的列名、数值及物理页码。"""
        docs = DirectoryLoader().load_data(DATA)
        self.assertGreaterEqual(len({d.metadata['source'] for d in docs}), 10)
        self.assertTrue({'.md', '.docx', '.pdf'} <= {d.metadata['file_type'] for d in docs})
        rows = [d for d in docs if d.metadata['source'].startswith('04_') and d.metadata['kind'] == 'table']
        pdf = next(d for d in rows if '文档类型：.pdf；' in d.text)
        self.assertIn('大小限制：150M', pdf.text)
        self.assertIn('页数限制：最多100页', pdf.text)
        self.assertEqual(pdf.metadata['page_number'], 3)
        self.assertEqual(len([d for d in rows if '文档类型：.pdf；' in d.text]), 1)

    def test_docx_paragraph_table_order_and_locator(self):
        """验证 Word 段落与表格的先后顺序和块定位。"""
        with tempfile.TemporaryDirectory() as tmp:
            doc = WordDocument(); doc.add_heading('说明', 0)
            doc.add_paragraph('前面的正文')
            table = doc.add_table(rows=2, cols=2)
            for c, v in zip(table.rows[0].cells, ['格式', '限制']): c.text = v
            for c, v in zip(table.rows[1].cells, ['PDF', '150MB']): c.text = v
            doc.add_paragraph('后面的正文'); doc.save(Path(tmp) / 'sample.docx')
            docs = DirectoryLoader().load_data(Path(tmp))
            self.assertIn('前面的正文', docs[0].text)
            self.assertEqual(docs[1].text, '格式：PDF；限制：150MB')
            self.assertIn('后面的正文', docs[2].text)
            self.assertNotIn('page_number', docs[1].metadata)

    def test_headerless_faq_keeps_first_answer_without_polluting_other_rows(self):
        """确认无表头 FAQ 的首条问答独立保留。"""
        rows = table_records([['最大文件？', '150MB'], ['能同步吗？', '不能']])
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0][1], '问题：最大文件？；回答：150MB')
        self.assertNotIn('150MB', rows[1][1])

    def test_hidden_symlink_and_empty_sources(self):
        """验证隐藏文件和链接被跳过，空正文报告错误。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'a.md').write_text('# A\n有效正文')
            (root/'.secret.md').write_text('不应读取')
            (root/'link.md').symlink_to(root/'a.md')
            (root/'unused.json').write_text('{}')
            self.assertEqual(len(DirectoryLoader().load_data(root)), 1)
            (root/'a.md').write_text('')
            with self.assertRaisesRegex(ValueError, '有效正文'):
                DirectoryLoader().load_data(root)

    @unittest.skipUnless(DATA.is_dir() and any(DATA.iterdir()), "需要本地小艺实验语料")
    def test_node_budget_ids_and_table_labels(self):
        """检查切分预算、节点 ID 的稳定性及来源定位。"""
        docs = DirectoryLoader().load_data(DATA)
        nodes = Pipeline.split_documents(docs)
        self.assertTrue(all(token_count(n.text) <= 512 for n in nodes))
        self.assertEqual([n.node_id for n in nodes], [n.node_id for n in Pipeline.split_documents(docs)])
        self.assertTrue(all(n.ref_doc_id and n.metadata['locator'] for n in nodes))
        with self.assertRaises(ValueError): Pipeline.split_documents(docs, 100, 20)


class LifecycleTests(unittest.TestCase):
    def setUp(self):
        """创建隔离的临时语料、索引路径和可计数的测试向量服务。"""
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name); self.data = self.root/'data'; self.data.mkdir()
        self.index = self.root/'index'
        self.pipeline = Pipeline(self.data, self.index)
        (self.data/'a.md').write_text('# 设备规则\n## 规则\n蓝牙需要打开。')
        (self.data/'b.md').write_text('# 文件规则\n## 规则\nPDF最大150MB。')
        self.embed = CountingEmbedding(embed_dim=8)

    def build(self, **kwargs):
        """用当前测试语料和向量配置构建快照，允许覆盖切分等参数。"""
        return self.pipeline.build_index(self.embed, IDENTITY, **kwargs)

    def test_repeated_build_reuses_snapshot_without_api(self):
        """验证语料不变时不调用向量服务。"""
        first = self.build(); calls = self.embed.calls
        second = self.build()
        self.assertEqual(second['revision'], first['revision'])
        self.assertEqual(second['embedded'], 0)
        self.assertEqual(calls, self.embed.calls)
        r = HybridRetriever(self.index, self.data, self.embed, IDENTITY)
        self.assertTrue(r.retrieve('PDF', 'vector', 1, 2))
        self.assertEqual(calls, self.embed.calls)

    def test_add_modify_delete_and_reuse_unchanged_embeddings(self):
        """验证增删改后的快照只重算发生变化的内容。"""
        self.build(); calls = self.embed.calls
        (self.data/'a.md').write_text('# 设备规则\n## 规则\n蓝牙与Wi-Fi需要打开。')
        (self.data/'c.md').write_text('# 新功能\n## 规则\n支持语音翻译。')
        with self.assertRaisesRegex(ValueError, '过期'):
            HybridRetriever(self.index, self.data)
        result = self.build()
        self.assertEqual(result['modified'], ['a.md'])
        self.assertEqual(result['added'], ['c.md'])
        self.assertEqual(result['embedded'], 2)
        self.assertEqual(self.embed.calls - calls, 2)
        self.assertEqual(result['reused'], 1)
        (self.data/'b.md').unlink()
        result = self.build()
        self.assertEqual(result['deleted'], ['b.md']); self.assertEqual(result['embedded'], 0)
        _, _, nodes = self.pipeline.read_index_version()
        self.assertNotIn('b.md', {n.metadata['source'] for n in nodes})
        r = HybridRetriever(self.index, self.data, self.embed, IDENTITY)
        self.assertFalse(any(h.node.metadata['source']=='b.md' for h in r.retrieve('PDF', 'vector', 2, 5)))

    def test_failed_embedding_keeps_previous_version(self):
        """模拟向量服务失败，检查旧快照仍可读取。"""
        first = self.build()
        (self.data/'c.md').write_text('# 新文件\n需要向量化的新正文')
        self.embed.fail = True
        with self.assertRaises(RuntimeError): self.build()
        self.assertEqual(self.pipeline.current_revision().name, first['revision'])
        self.assertEqual(self.pipeline.read_index_version()[1]['node_count'], 2)

    def test_failed_storage_publish_keeps_previous_version(self):
        """模拟快照写入失败，检查当前版本和历史目录完整。"""
        first = self.build()
        (self.data/'c.md').write_text('# C\n新的规则')
        with patch('src.pipeline.write_json', side_effect=OSError('disk failure')):
            with self.assertRaises(OSError): self.build()
        self.assertEqual(self.pipeline.current_revision().name, first['revision'])
        self.assertEqual(len(list((self.index/'revisions').iterdir())), 1)

    def test_config_changes_require_rebuild_and_query_rejects_mismatch(self):
        """验证切分配置变更需重建，查询拒绝不匹配的向量模型。"""
        self.build()
        with self.assertRaisesRegex(ValueError, 'rebuild'): self.build(chunk_size=384)
        r = HybridRetriever(self.index, self.data, self.embed, {'model':'other'})
        with self.assertRaisesRegex(ValueError, '不一致'): r.retrieve('问题', 'vector')
        rebuilt = self.build(chunk_size=384, rebuild=True)
        self.assertEqual(rebuilt['embedded'], 2)

    def test_source_change_during_build_is_not_published(self):
        """确认构建中源文件变化时不发布快照。"""
        first = self.build()
        (self.data/'a.md').write_text('# A\n已修改')
        with patch('src.pipeline.fingerprints', side_effect=[{'a.md':'start'}, {'a.md':'end'}]):
            with self.assertRaisesRegex(ValueError, '过程中'): self.build()
        self.assertEqual(self.pipeline.current_revision().name, first['revision'])

    def test_tampered_snapshot_is_rejected(self):
        """检查节点文件被修改时触发完整性校验。"""
        self.build()
        path = self.pipeline.current_revision()/'nodes.json'
        path.write_text('[]')
        with self.assertRaisesRegex(ValueError, '校验'): self.pipeline.read_index_version()

    def test_explicit_rebuild_recovers_corrupt_snapshot(self):
        """验证显式重建能够恢复损坏的节点快照。"""
        self.build()
        (self.pipeline.current_revision()/'nodes.json').write_text('[]')
        result = self.build(rebuild=True)
        self.assertEqual(result['embedded'], 2)
        self.assertEqual(len(self.pipeline.read_index_version()[2]), 2)

    def test_sparse_query_needs_no_embedding_and_empty_match_returns_empty(self):
        """检查纯 BM25 可离线查询，未命中时返回空列表。"""
        self.build()
        retriever = HybridRetriever(self.index, self.data)
        self.assertEqual(retriever.retrieve('xyzunknownterm', 'bm25'), [])
        with self.assertRaisesRegex(ValueError, '需要配置'):
            retriever.retrieve('文件', 'vector')

    def test_query_rejects_wrong_embedding_dimensions(self):
        """确认问题向量维度与建库维度不一致时拒绝检索。"""
        self.build()
        retriever = HybridRetriever(self.index, self.data, CountingEmbedding(embed_dim=4), IDENTITY)
        with self.assertRaisesRegex(ValueError, '维度'):
            retriever.retrieve('文件', 'vector')


def hit(text, identity='a', source='test.md'):
    """构造具有指定来源和稳定 ID 的检索命中。"""
    return RetrievalHit(TextNode(text=text, id_=identity,
                        metadata={'source':source,'locator':'第 1 页'}), 0.8)


class RetrievalTests(unittest.TestCase):
    def test_rrf_rank_not_raw_score_and_no_mutation(self):
        """检查融合依据排名且保留通道原分数。"""
        a, b, c = hit('A','a'), hit('B','b'), hit('C','c')
        a.score=10000; b.score=.01
        fused=reciprocal_rank_fusion({'vector':[a,b], 'bm25':[c,b]},3)
        self.assertEqual(fused[0].node.node_id,'b')
        self.assertAlmostEqual(fused[0].score,2/62)
        self.assertEqual(a.score,10000); self.assertEqual(b.score,.01)
        self.assertEqual(set(fused[0].routes), {'vector','bm25'})

    def test_rrf_duplicate_candidate_counted_once_per_route(self):
        """检查同一通道的重复候选只贡献一次分数。"""
        a=hit('A')
        fused=reciprocal_rank_fusion({'vector':[a,a]},5)
        self.assertEqual(len(fused),1);self.assertAlmostEqual(fused[0].score,1/61)

    def test_context_budget_and_deduplication(self):
        """验证证据装入预算时去重且不截断片段。"""
        a=hit('正文'*100)
        evidence,selected=pack_evidence([a,a,hit('其他','b')],300)
        self.assertEqual(len(selected),2)
        self.assertLessEqual(token_count(evidence),300)
        self.assertEqual(pack_evidence([hit('长正文'*1000)],64),('',[]))

    def test_empty_context_does_not_call_model(self):
        """确认没有证据时直接返回资料不足。"""
        llm=Mock()
        self.assertEqual(answer(llm,'问题',[])['status'],'insufficient')
        llm.chat.assert_not_called()

    def test_answer_requires_valid_citation_and_protocol(self):
        """检查回答结构、引用范围以及正文与列表的一致性。"""
        llm=Mock()
        llm.chat.return_value=SimpleNamespace(message=SimpleNamespace(content=json.dumps(
            {'status':'answered','answer':'根据资料限制为150MB。[1]','citations':[1]})))
        self.assertEqual(answer(llm,'限制',[hit('150MB')])['citations'],[1])
        for response in [{'status':'answered','answer':'150MB [2]','citations':[2]},
                         {'status':'answered','answer':'150MB','citations':[]},
                         {'status':'answered','answer':'150MB [1]','citations':[]}]:
            llm.chat.return_value.message.content=json.dumps(response)
            with self.assertRaises(ValueError): answer(llm,'限制',[hit('150MB')])

    def test_model_config_repr_and_identity_exclude_secrets(self):
        """检查配置展示和持久化标识不会包含密钥。"""
        config=ModelConfig('openai','model','https://example.com/private','secret-example')
        self.assertNotIn('secret-example',repr(config))
        self.assertNotIn('private',repr(config))
        self.assertNotIn('secret-example',json.dumps(config.identity))

    def test_grouped_citations_are_validated(self):
        """验证分组引用的每个编号均参与校验。"""
        result=parse_answer(json.dumps({'status':'answered','answer':'结论[1, 2]','citations':[1,2]}),2)
        self.assertEqual(result['citations'],[1,2])
        with self.assertRaises(ValueError):
            parse_answer(json.dumps({'status':'answered','answer':'结论[1, 3]','citations':[1,3]}),2)

    def test_one_protocol_retry_then_success_is_visible(self):
        """确认一次纠错后的成功回答记录两次生成。"""
        llm=Mock()
        def response(data):
            """构造包含 JSON 正文的模拟模型响应。"""
            return SimpleNamespace(message=SimpleNamespace(content=json.dumps(data)))
        llm.chat.side_effect=[response({'status':'answered','answer':'结论','citations':[]}),
                              response({'status':'answered','answer':'结论[1]','citations':[1]})]
        result=answer(llm,'问题',[hit('证据')])
        self.assertEqual(result['generation_attempts'],2)
        self.assertEqual(llm.chat.call_count,2)

    def test_evidence_metrics_require_source_and_all_facts(self):
        """检查指标同时考虑来源匹配和多组必要事实。"""
        groups=[[{'source':'test.md','contains':['150MB']}], [{'source':'other.md','contains':['100页']}]]
        metrics=retrieval_metrics([hit('150MB')],groups)
        self.assertEqual(metrics['hit'],1); self.assertEqual(metrics['evidence_recall'],.5)
        self.assertEqual(metrics['all_evidence'],0)
        self.assertFalse(matches(hit('150MB',source='wrong.md').node,groups[0][0]))
        self.assertIsNone(retrieval_metrics([],[]))

    @unittest.skipUnless(DATA.is_dir() and any(DATA.iterdir()), "需要本地小艺实验语料")
    @unittest.skipUnless((EXPERIMENT / "evaluation/questions.jsonl").is_file(), "需要本地评估题集")
    def test_fixed_evaluation_gold_exists_in_corpus(self):
        """核对固定问题集的原文标注仍存在于当前语料。"""
        nodes=Pipeline.split_documents(DirectoryLoader().load_data(DATA))
        cases=read_cases(EXPERIMENT/'evaluation/questions.jsonl',nodes)
        self.assertEqual(len(cases),24)


if __name__ == '__main__':
    unittest.main()
