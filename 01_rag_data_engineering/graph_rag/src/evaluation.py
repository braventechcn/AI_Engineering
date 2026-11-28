"""区分标准答案的字符串匹配、支持文章命中以及实际上下文中的标注句覆盖。"""

import re
import string
from collections import Counter


def answer_tokens(text):
    """按 HotpotQA 官方评估顺序处理小写、ASCII 标点、英文冠词和空白。"""
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\b(a|an|the)\b", " ", text).split()


def answer_scores(prediction, gold):
    """返回标准短答案 EM 和按 token 交集计算的 F1。"""
    p, g = answer_tokens(prediction), answer_tokens(gold)
    exact = float(p == g)
    if p != g and any(tokens in (["yes"], ["no"], ["noanswer"]) for tokens in (p, g)):
        return exact, 0.0
    common = sum((Counter(p) & Counter(g)).values())
    return exact, 2 * common / (len(p) + len(g)) if common else 0.0


def evidence_scores(evidence, facts):
    """只在正确文章内匹配标注原句，每个标注句须完整出现于一个已装入的片段。"""
    by_title = {}
    for item in evidence:
        by_title.setdefault(item["title"], []).append(item["text"])
    covered = []
    for f in facts:
        phrase = " ".join(f["text"].split())
        if any(
            phrase in " ".join(text.split()) for text in by_title.get(f["title"], [])
        ):
            covered.append([f["title"], f["sentence_index"]])
    titles = {f["title"] for f in facts}
    return dict(
        both_articles=titles <= set(by_title),
        all_facts=len(covered) == len(facts),
        fact_recall=len(covered) / len(facts),
        covered=covered,
    )


MODES = ("hybrid", "graph")


def grade(case, outputs):
    """模型回答完成后才核对 gold，分别评分上下文和回答实际引用的证据。"""
    for row in outputs.values():
        g = row["generation"]
        em, f1 = answer_scores(g["answer"], case["answer"])
        context = evidence_scores(row["evidence"], case["supporting_facts"])
        cited = [row["evidence"][i - 1] for i in g["citations"]]
        row["score"] = dict(
            em=em,
            f1=f1,
            **context,
            cited_all=evidence_scores(cited, case["supporting_facts"])["all_facts"],
            grounded_em=em * context["all_facts"],
        )
    return dict(**case, outputs=outputs)


def summarize(rows):
    """对配对样本按题宏平均，各组始终使用相同题数。"""
    summary = {}
    for mode in MODES:
        scores = [row["outputs"][mode]["score"] for row in rows]
        summary[mode] = {
            k: sum(s[k] for s in scores) / len(scores)
            for k in (
                "em",
                "f1",
                "both_articles",
                "all_facts",
                "fact_recall",
                "cited_all",
                "grounded_em",
            )
        }
    return summary
