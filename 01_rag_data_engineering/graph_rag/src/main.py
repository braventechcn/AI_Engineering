"""运行固定题集或查看一道多跳问答的完整证据。"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from .config import DATA, REPORT, digest
from .pipeline import write_json
from .evaluation import grade, summarize
from .service import GraphQAService


def main():
    """
    从命令行复查已有报告、查询单题或运行整份配对评估

    Description:
        --inspect 只读取报告，--question 在同一服务上运行两组问答，两者均省略时才并发评估并保存汇总
    """
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--question", help="实时查询一道自定义问题")
    mode.add_argument(
        "--inspect", metavar="ID", help="离线复查报告内一道题的完整检索记录"
    )
    parser.add_argument("--workers", type=int, default=3, choices=range(1, 9))
    args = parser.parse_args()
    # Step 1  离线复查直接读取报告，跳过索引与模型初始化
    if args.inspect:
        if not REPORT.is_file():
            parser.error("尚无评估报告，请先运行完整评估")
        rows = json.loads(REPORT.read_text())["rows"]
        case = next((row for row in rows if row["id"] == args.inspect), None)
        if case is None:
            parser.error(f"报告中没有此题 ID: {args.inspect}")
        print(json.dumps(case, ensure_ascii=False, indent=2))
        return
    # Step 2  建立版本一致的服务，单题查询完成后即可返回
    service = GraphQAService.from_corpus()
    if args.question:
        print(json.dumps(service.query(args.question), ensure_ascii=False, indent=2))
        return
    # Step 3  逐题运行两组问答，再与标注对照并汇总报告
    cases = [
        json.loads(s) for s in (DATA / "evaluation.jsonl").read_text().splitlines()
    ]
    # 单线程先加载只读向量索引，避免并发首查重复加载存储。
    service.retriever.dense(cases[0]["question"], 20)
    rows = []
    with ThreadPoolExecutor(max_workers=args.workers) as workers:
        for case, result in zip(
            cases, workers.map(service.query, [c["question"] for c in cases]), strict=True
        ):
            rows.append(grade(case, result))
            print(f"{len(rows)}/{len(cases)} {case['id']}", flush=True)
    report = dict(
        settings=service.settings,
        group_sizes={k: sum(c["group"] == k for c in cases) for k in ("new", "demo")},
        dataset_digest=digest(cases),
        summary=summarize(rows),
        new_only=summarize([r for r in rows if r["group"] == "new"]),
        rows=rows,
    )
    write_json(REPORT, report)
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
