"""区分标准答案的字符串匹配、支持文章命中以及实际上下文中的标注句覆盖。"""

import re
import string
from collections import Counter


def answer_tokens(text):
    """
    将英文答案规范化为用于比较的 token

    Params:
        text: 模型短答案或标注答案

    Returns:
        依次处理大小写、ASCII 标点、冠词和空白后的词列表
    """
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\b(a|an|the)\b", " ", text).split()


def answer_scores(prediction, gold):
    """
    比较规范化后的答案是否完全一致，并计算重合词的 F1

    Params:
        prediction: 模型生成的短答案
        gold: 数据集标注答案

    Returns:
        (精确匹配 EM, 词级 F1)，yes、no 或 noanswer 与对方不相等时 F1 为零
    """
    p, g = answer_tokens(prediction), answer_tokens(gold)
    exact = float(p == g)
    if p != g and any(tokens in (["yes"], ["no"], ["noanswer"]) for tokens in (p, g)):
        return exact, 0.0
    common = sum((Counter(p) & Counter(g)).values())
    return exact, 2 * common / (len(p) + len(g)) if common else 0.0


def evidence_scores(evidence, facts):
    """
    核对正确文章中的标注原句是否进入本组证据

    Params:
        evidence: 已打包或实际被引用的片段记录
        facts: 题目标注的文章标题、原句下标和句子文本

    Description:
        折叠空白后，每个原句须在同一篇文章的单个片段内完整出现

    Returns:
        both_articles、all_facts、fact_recall 以及已覆盖的标题与句子下标 covered
    """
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
    """
    在模型完成问答后，分别评估答案、全部上下文和引用子集

    Params:
        case: 含标准答案及 supporting_facts 的题目
        outputs: 两组查询结果，评分写入各组的 score 字段

    Returns:
        原题字段和带评分的 outputs，可作为报告中的一行
    """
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
    """
    汇总配对实验中两组在同一批题目上的表现

    Params:
        rows: 已评分且非空的逐题记录

    Returns:
        分别以 hybrid、graph 为键的指标字典，各项指标按题取平均
    """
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
