"""独立命令行：inspect / build / query / evaluate。"""

import argparse
import json
import logging
import sys
from pathlib import Path

from openai import APIError

from .config import INDEX_DIR, REPORTS, DATA, EXPERIMENT, make_embedding, make_llm, model_config
from .evaluation import evaluate, read_cases
from .pipeline import build_index, inspect_documents, write_json
from .retrieval import MODES, DashScopeReranker, HybridRetriever
from .service import HybridQAService


def parser():
    """定义检查、建库、查询和评估子命令及其默认路径。"""
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    for name in ('inspect', 'build', 'query', 'evaluate'):
        s = sub.add_parser(name)
        s.add_argument('--data-dir', type=Path, default=DATA)
        if name in ('inspect', 'build'):
            s.add_argument('--chunk-size', type=int, default=512)
            s.add_argument('--overlap', type=int, default=64)
        if name != 'inspect':
            s.add_argument('--index-dir', type=Path, default=None)
        if name == 'inspect':
            s.add_argument('--output', type=Path, default=REPORTS / 'inspection' / 'inspection.json')
        if name == 'build':
            s.add_argument('--rebuild', action='store_true')
        if name in ('query', 'evaluate'):
            s.add_argument('--top-k', type=int, default=5)
            s.add_argument('--candidate-k', type=int, default=20)
            s.add_argument('--context-budget', type=int, default=4096)
        if name == 'query':
            s.add_argument('--question', required=True)
            s.add_argument('--mode', choices=MODES, default='hybrid')
            s.add_argument('--retrieve-only', action='store_true')
            s.add_argument('--output', type=Path)
        if name == 'evaluate':
            s.add_argument('--cases', type=Path, default=EXPERIMENT / 'evaluation' / 'questions.jsonl')
            s.add_argument('--modes', nargs='+', choices=MODES, default=['vector', 'bm25', 'hybrid'])
            s.add_argument('--with-answers', action='store_true')
            s.add_argument('--output', type=Path, default=REPORTS / 'evaluation' / 'retrieval_evaluation.json')
    return p


def save(path, result):
    """创建输出目录并将命令结果写为 UTF-8 JSON。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, result)


def main(argv=None):
    """执行选定子命令，成功时返回 0，已处理的输入或服务错误返回 1。"""
    args = parser().parse_args(argv)
    if hasattr(args, "index_dir") and args.index_dir is None:
        args.index_dir = INDEX_DIR
    logging.basicConfig(level=logging.WARNING)
    for name in ('httpx', 'httpx2', 'httpcore', 'openai'):
        logging.getLogger(name).setLevel(logging.ERROR)
    try:
        if args.command == 'inspect':
            preview = inspect_documents(args.data_dir, args.chunk_size, args.overlap)
            save(args.output, preview)
            result = {**preview['summary'], 'output': str(args.output)}
        elif args.command == 'build':
            config = model_config(embedding=True)
            result = build_index(args.data_dir, args.index_dir, make_embedding(config), config.identity,
                                 args.chunk_size, args.overlap, args.rebuild)
        else:
            if not 1 <= args.top_k <= args.candidate_k <= 100:
                raise ValueError('需满足 1 <= top_k <= candidate_k <= 100')
            modes = [args.mode] if args.command == 'query' else args.modes
            config = model_config(embedding=True) if any(m != 'bm25' for m in modes) else None
            retriever = HybridRetriever(args.index_dir, args.data_dir, make_embedding(config) if config else None,
                                  config.identity if config else None,
                                  DashScopeReranker() if any(m.endswith("_rerank") for m in modes) else None)
            if args.command == 'query':
                service = HybridQAService(retriever)
                outputs = service.query(args.question, mode=args.mode, top_k=args.top_k,
                                        candidate_k=args.candidate_k, context_budget=args.context_budget,
                                        generate=not args.retrieve_only)
                result = {'question': args.question, 'revision': service.settings['index_revision'], **outputs}
                if args.output:
                    save(args.output, result)
            else:
                cases = read_cases(args.cases, retriever.nodes)
                llm_config = model_config() if args.with_answers else None
                report = evaluate(retriever, cases, list(dict.fromkeys(modes)), args.top_k, args.candidate_k,
                                  make_llm(llm_config) if llm_config else None, args.context_budget,
                                  llm_config.identity if llm_config else None,
                                  progress=lambda case_id: print(f'完成 {case_id}', file=sys.stderr, flush=True))
                report["rerank_model"] = retriever.reranker.model if retriever.reranker else None
                save(args.output, report)
                result = {'summary': report['summary'], 'output': str(args.output)}
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except APIError as exc:
        # 原始 API 错误可能包含请求头、服务地址或响应详情，只输出安全诊断。
        print(f'模型 API 请求失败：{type(exc).__name__}，HTTP {getattr(exc, "status_code", None)}。'
              '请检查渠道、模型权限、网络及额度。', file=sys.stderr)
        return 1
    except ImportError:
        print('缺少运行依赖，请安装 hybrid_rag/requirements.txt。', file=sys.stderr)
        return 1
    except (ValueError, OSError) as exc:
        print(f'实验失败：{exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
