import csv
import tempfile
import unittest
from pathlib import Path

from openpyxl import Workbook
from llama_index.core.embeddings import MockEmbedding
from src.loaders import DirectoryLoader
from src.pipeline import Pipeline
from src.retrieval import HybridRetriever
from src.service import pack_evidence
from src.evaluation import raw_metrics, retrieval_metrics


class MixedCorpusTests(unittest.TestCase):
    def test_table_records_survive_build_query_and_delete(self):
        """验证独立表格的字段与逻辑行能完成建库、查询和删除。"""
        with tempfile.TemporaryDirectory() as tmp:
            data, index = Path(tmp)/'data', Path(tmp)/'index'
            data.mkdir()
            (data/'帮助.md').write_text('# 设置\n打开设置菜单')
            with (data/'套餐.csv').open('w', encoding='utf-8-sig', newline='') as f:
                csv.writer(f).writerows([['套餐', '条件'], ['蓝鲸套餐', '含逗号,\n仅本地'], ['编码','001']])
            book = Workbook()
            book.active.append(['数量','启用'])
            book.active.append([0,False])
            sheet = book.create_sheet('规格')
            sheet.append(['项目','值'])
            sheet.append(['并发',8])
            book.save(data/'规则.xlsx')
            docs = DirectoryLoader().load_data(data)
            self.assertEqual(len(docs),5)
            self.assertTrue(any('含逗号,\n仅本地' in d.text and d.metadata['row_number']==2 for d in docs))
            self.assertTrue(any('数量：0；启用：False' in d.text for d in docs))
            self.assertTrue(any(d.metadata['locator']=='规格 / 行 2' for d in docs))
            self.assertTrue(any('001' in d.text for d in docs))
            model = MockEmbedding(embed_dim=8)
            pipeline = Pipeline(data, index)
            pipeline.build_index(model,{'model':'test'})
            result = HybridRetriever(index,data).retrieve('蓝鲸套餐','bm25',1,5)
            self.assertEqual(result[0].node.metadata['source'],'套餐.csv')
            (data/'套餐.csv').unlink()
            updated = pipeline.build_index(model,{'model':'test'})
            self.assertEqual(updated['deleted'],['套餐.csv'])
            self.assertEqual(updated['embedded'],0)

    def test_neighbourhood_expands_evidence_without_changing_matched_text(self):
        """区分原始命中与邻节补充的证据，并检查来源边界。"""
        with tempfile.TemporaryDirectory() as tmp:
            data, index = Path(tmp)/'data', Path(tmp)/'index'
            data.mkdir()
            (data/'指南.md').write_text('# 指南\n## 安装\n蓝鲸组件安装\n## 条件\n北斗芯片可用')
            (data/'other.md').write_text('# 独立规则\n其他规则')
            Pipeline(data, index).build_index(MockEmbedding(embed_dim=8), {'model':'test'})
            retriever = HybridRetriever(index, data)
            hits = retriever.retrieve('蓝鲸', 'bm25', 1, 3)
            self.assertEqual(len(hits), 1)
            self.assertIn('北斗芯片', hits[0].node.text)
            self.assertNotIn('北斗芯片', hits[0].node.metadata['matched_text'])
            self.assertNotIn('其他规则', hits[0].node.text)
            evidence = [[{'source':'指南.md', 'contains':['北斗芯片']}]]
            self.assertEqual(raw_metrics(hits, evidence)['hit'], 0)
            self.assertEqual(retrieval_metrics(hits, evidence)['hit'], 1)
            self.assertEqual(len(pack_evidence(hits + hits)[1]), 1)

    def test_extra_fields_are_reported(self):
        """验证数据字段超出表头时报告错误。"""
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp)/'x.csv').write_text('编号,名称\n1,项目,额外值\n')
            with self.assertRaisesRegex(ValueError,'超出表头'):
                DirectoryLoader().load_data(tmp)
