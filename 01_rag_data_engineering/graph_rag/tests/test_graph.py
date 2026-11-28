"""覆盖标题消歧、跨文档扩展和多跳证据评分的边界条件。"""

from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from llama_index.core.schema import TextNode
from src.retrieval import RetrievalHit
from src.graph import GraphEdge, GraphRetriever, candidate_mentions
from src.evaluation import answer_scores, evidence_scores


def node(identity, source, text):
    """用独立的片段 ID 与条目名构造最小的 LlamaIndex 节点。"""
    return TextNode(id_=identity, text=text, metadata={"source": source})


class GraphTests(TestCase):
    """从合成的微型语料验证边的来源、方向和评分，无需模型服务。"""

    def test_ambiguous_alias_is_not_a_link(self):
        """两个标题共享简称时不连边，正文的唯一全称仍可链接。"""
        with TemporaryDirectory() as directory:
            corpus = Path(directory)
            articles = {
                "Festival": "Solaris was featured. The director visited North Hall.",
                "Solaris (film)": "A motion picture.",
                "Solaris (novel)": "A novel.",
                "North Hall": "A concert venue.",
            }
            nodes = []
            for title, body in articles.items():
                source = title + ".md"
                (corpus / source).write_text(f"# {title}\n\n{body}\n")
                nodes.append(node(title, source, body))
            mentions = candidate_mentions(nodes, corpus)
            self.assertEqual(
                [(m["source"], m["target"]) for m in mentions],
                [("Festival.md", "North Hall.md")],
            )
            self.assertEqual(mentions[0]["quote"], articles["Festival"])

    def test_reverse_traversal_returns_relation_bearing_chunk(self):
        """反向到来源条目时只取含关系原句的片段，允许它位于原候选池外。"""
        city = node("city", "City.md", "The city has a nickname.")
        nearby = node("nearby", "Park.md", "A park.")
        arena = node("arena", "Arena.md", "The arena is located in City.")
        other = node("other", "Arena.md", "The arena opened long ago.")
        edge = GraphEdge("Arena.md", "City.md", "is located in", "arena", 0, arena.text)
        graph = GraphRetriever({"edges": [asdict(edge)]}, [city, nearby, other, arena])
        hits, paths = graph.retrieve(
            "Which arena is located in the city?", [RetrievalHit(city, 1), RetrievalHit(nearby, 0.5)]
        )
        self.assertEqual([h.node.node_id for h in hits], ["city", "nearby", "arena"])
        self.assertEqual(paths[0]["edge"]["quote"], arena.text)
        hits, paths = graph.retrieve("Which city?", [RetrievalHit(other, 1), RetrievalHit(nearby, 0.5)])
        self.assertEqual(paths, [])
        self.assertEqual(len(hits), 2)

    def test_topic_and_sentence_are_both_required(self):
        """别的条目里的同文无法补齐第二跳，命中标题也不足以证明命中原句。"""
        facts = [
            dict(title="Club", text="Plays here.", sentence_index=0),
            dict(title="Arena", text="Seats 300.", sentence_index=4),
        ]
        evidence = [
            dict(title="Club", text="Plays here. Seats 300."),
            dict(title="Arena", text="The arena opened in 2000."),
        ]
        score = evidence_scores(evidence, facts)
        self.assertTrue(score["both_articles"])
        self.assertFalse(score["all_facts"])
        self.assertEqual(score["fact_recall"], 0.5)

    def test_answer_normalization(self):
        """引号和冠词归一化后可以精确匹配，数字混淆不应得分。"""
        self.assertEqual(answer_scores("The Queen City", '"Queen City"'), (1.0, 1.0))
        self.assertEqual(answer_scores("4,000", "3,677 seated"), (0.0, 0.0))
