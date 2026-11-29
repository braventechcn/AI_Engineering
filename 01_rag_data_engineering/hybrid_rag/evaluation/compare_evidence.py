"""根据已保存的回答记录，计算实际送入生成模型的证据覆盖情况。"""

import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

from llama_index.core.schema import TextNode

from src.config import EXPERIMENT
from src.evaluation import retrieval_metrics
from src.retrieval import RetrievalHit
from src.service import pack_evidence
from src.utils import digest, token_count


def summarize(path):
    """
    从逐题报告重新计算预算内的证据覆盖与平均 token 数

    Params:
        path: 含逐题命中记录的评估报告路径

    Returns:
        各模式有证据标注的题数、预算内覆盖全部必要证据的题数和平均证据 token 数
    """
    report = json.loads(path.read_text())
    cases = [json.loads(s) for s in (EXPERIMENT / 'evaluation/questions.jsonl').read_text().splitlines() if s]
    if digest(cases) != report['evaluation_fingerprint']:
        raise ValueError('问题集已经变化')
    gold = {c['id']: c['evidence'] for c in cases}
    grouped = defaultdict(list)
    for row in report['results']:
        if not gold[row['id']]:
            continue
        evidence = [RetrievalHit(TextNode(text=h['text'], metadata=h['metadata']), h['score'])
                    for h in row['hits']]
        text, selected = pack_evidence(evidence, report['context_budget'])
        metrics = retrieval_metrics(selected, gold[row['id']])
        grouped[row['mode']].append((metrics['all_evidence'], token_count(text)))
    return {mode: {'questions': len(rows), 'all_evidence_in_prompt': sum(r[0] for r in rows),
                   'mean_evidence_tokens': round(mean(r[1] for r in rows))} for mode, rows in grouped.items()}


if __name__ == '__main__':
    for name in sys.argv[1:]:
        print(name, json.dumps(summarize(Path(name)), ensure_ascii=False))
