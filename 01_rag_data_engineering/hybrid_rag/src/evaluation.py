"""使用固定原文证据评估检索；答案检查是可解释的规则检查，不冒充语义评分。"""

import json
import time
from datetime import datetime, timezone

from .config import EXPERIMENT, make_llm, model_config
from .retrieval import DashScopeReranker
from .service import SYSTEM, answer
from .utils import canonical, digest


def matches(node, gold):
    """
    检查单个节点的来源及正文是否覆盖一组标注短语

    Params:
        node: 待核对的检索节点
        gold: 包含 source 和 contains 的一条标注

    Returns:
        来源相符且所需短语都在同一节点时为 True
    """
    return node.metadata['source'] == gold['source'] and all(
        canonical(s) in canonical(node.text) for s in gold['contains'])


def read_cases(path, nodes):
    """
    读取 JSONL 题集，验证问题 ID、预期状态及证据是否存在于当前语料

    Params:
        path: 本次操作的文件路径
        nodes: 当前索引的节点列表

    Returns:
        按 JSONL 原始顺序排列的题目列表
    """
    cases = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not cases or len({c['id'] for c in cases}) != len(cases):
        raise ValueError("评估集为空或问题 ID 重复")
    for case in cases:
        if case['expected_status'] not in ('answered', 'insufficient', 'clarify'):
            raise ValueError("评估问题的预期状态无效")
        if case['expected_status'] == 'answered' and not case['evidence']:
            raise ValueError("可回答问题必须标注原文证据")
        for group in case['evidence']:
            # 每组代表一个必要事实，组内允许多个等价来源，组间要求同时覆盖。
            if not group or not any(all(any(node.metadata['source'] == gold['source'] and
                                           canonical(phrase) in canonical(node.text) for node in nodes)
                                       for phrase in gold['contains']) for gold in group):
                raise ValueError(f"评估证据未在当前语料中找到：{case['id']}")
    return cases


def retrieval_metrics(hits, evidence):
    """
    按来源和必要证据组计算命中、覆盖及首个相关片段的倒数排名

    Params:
        hits: 按相关性排序的 RetrievalHit 列表
        evidence: 题目要求覆盖的证据组，组内可有多个等价来源

    Returns:
        命中、证据覆盖和倒数排名指标，无标注证据时返回 None
    """
    if not evidence:
        return None
    found = [any(all(any(hit.node.metadata['source'] == gold['source'] and
                         canonical(phrase) in canonical(hit.node.text) for hit in hits)
                     for phrase in gold['contains']) for gold in group) for group in evidence]
    rank = next((i for i, hit in enumerate(hits, 1)
                 if any(matches(hit.node, gold) for group in evidence for gold in group)), None)
    return {"hit": float(any(found)), "evidence_recall": sum(found) / len(found),
            "all_evidence": float(all(found)), "reciprocal_rank": 1 / rank if rank else 0.0}


def raw_metrics(hits, evidence):
    """
    按原始索引片段计召回，单独衡量邻节扩展带来的证据覆盖

    Params:
        hits: 按相关性排序的 RetrievalHit 列表
        evidence: 题目要求覆盖的证据组，组内可有多个等价来源

    Returns:
        仅按原始匹配文本计算的检索指标
    """
    from .retrieval import RetrievalHit
    original = []
    for h in hits:
        text = h.node.metadata.get('matched_text', h.node.text)
        original.append(RetrievalHit(h.node.model_copy(update={'text': text}), h.score))
    return retrieval_metrics(original, evidence)


def evaluate(retriever, cases, modes, top_k=5, candidate_k=20, llm=None, budget=4096,
             llm_identity=None, progress=None):
    """
    用同一题集比较检索模式，按需生成回答，返回逐题证据、指标和运行配置

    Params:
        retriever: 绑定到一个索引版本的检索器
        cases: 经过校验的问题与标注列表
        modes: 本次要对照的检索方式列表
        top_k: 最终返回的片段数量上限
        candidate_k: 每条召回通道的候选数量上限，至少为 top_k
        llm: 用于生成带引用回答的聊天客户端
        budget: 编号证据文本的 token 预算
        llm_identity: 写入评估报告的生成模型标识
        progress: 每题结束时接收题目 ID 的可选回调

    Returns:
        带有版本、配置、按模式汇总和逐题结果的报告
    """
    rows = []
    # Step 1  用同一题目逐个运行所选模式，记录原始和扩展命中
    for case in cases:
        for mode in modes:
            start = time.perf_counter()
            # 只有 question 进入检索；gold evidence 和参考答案不会传入模型。
            hits = retriever.retrieve(case['question'], mode, top_k, candidate_k)
            row = {"id": case['id'], "category": case['category'], "question": case['question'],
                   "mode": mode, "retrieval_seconds": round(time.perf_counter() - start, 4),
                   "metrics": raw_metrics(hits, case['evidence']),
                   "expanded_metrics": retrieval_metrics(hits, case['evidence']),
                   "hits": [h.record() for h in hits]}
            if llm is not None:
                try:
                    result = answer(llm, case['question'], hits, budget)
                except ValueError as exc:
                    row['generation_error'] = str(exc)
                    row['answer_checks'] = {'status_match': False, 'citation_ids_valid': False,
                                            'keypoint_coverage': None, 'semantic_correctness': 'not_generated'}
                    rows.append(row)
                    continue
                # 关键词检查仅用来筛查漏答；不能据此认定事实正确或引用蕴含成立。
                terms = case.get('answer_terms', [])
                row['generation'] = result
                row['answer_checks'] = {
                    'status_match': result['status'] == case['expected_status'],
                    'keypoint_coverage': sum(any(canonical(t) in canonical(result['answer']) for t in group)
                                             for group in terms) / len(terms) if terms else None,
                    'citation_ids_valid': True,
                    'semantic_correctness': 'requires_manual_review',
                }
            rows.append(row)
        if progress:
            progress(case['id'])
    # Step 2  按模式汇总指标，保留版本与题集指纹供复核
    summary = {}
    for mode in modes:
        selected = [r for r in rows if r['mode'] == mode]
        metrics = [r['metrics'] for r in selected if r['metrics'] is not None]
        item = {'retrieval_questions': len(metrics)}
        for key in ('hit', 'evidence_recall', 'all_evidence', 'reciprocal_rank'):
            item[key] = round(sum(m[key] for m in metrics) / len(metrics), 4) if metrics else None
        expanded = [r['expanded_metrics'] for r in selected if r['expanded_metrics'] is not None]
        item['expanded_all_evidence'] = sum(m['all_evidence'] for m in expanded) / len(expanded) if expanded else None
        if llm is not None:
            item['status_match_rate'] = sum(r['answer_checks']['status_match'] for r in selected) / len(selected)
        summary[mode] = item
    return {'created_at': datetime.now(timezone.utc).isoformat(), 'revision': retriever.manifest['revision'],
            'corpus_fingerprint': digest(retriever.manifest['files']), 'evaluation_fingerprint': digest(cases),
            'index_spec': retriever.manifest['spec'], 'llm': llm_identity,
            'generation_prompt_fingerprint': digest(SYSTEM) if llm is not None else None,
            'top_k': top_k, 'candidate_k': candidate_k, 'context_budget': budget,
            'summary': summary, 'results': rows}


def evaluate_service(service, modes, top_k, candidate_k, context_budget, generate, llm_provider):
    """
    在当前问答服务使用的索引上评估多种检索方式

    Params:
        service: 当前已发布的问答服务
        modes: 本次要对照的检索方式列表
        top_k: 最终返回的片段数量上限
        candidate_k: 每条召回通道的候选数量上限，至少为 top_k
        context_budget: 编号、来源和证据正文合计可用的 token 数
        generate: 是否根据选中的证据调用回答模型
        llm_provider: 回答模型渠道，未指定时沿用配置

    Returns:
        包含检索与可选回答评估结果以及重排模型名的报告
    """
    retriever = service.copy_retriever_for_evaluation()
    retriever.reranker = (
        DashScopeReranker() if any(m.endswith("_rerank") for m in modes) else None
    )
    cases = read_cases(
        EXPERIMENT / "evaluation" / "questions.jsonl", retriever.nodes
    )
    config = model_config(provider=llm_provider) if generate else None
    report = evaluate(
        retriever,
        cases,
        list(dict.fromkeys(modes)),
        top_k,
        candidate_k,
        make_llm(config) if config else None,
        context_budget,
        config.identity if config else None,
    )
    report["rerank_model"] = (
        retriever.reranker.model if retriever.reranker else None
    )
    return report
