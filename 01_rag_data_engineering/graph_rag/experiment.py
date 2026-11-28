"""兼容已有的 python -m graph_rag.experiment 命令。"""
from .src.main import main
from .src.service import GraphQAService

# 保留旧入口 Experiment(corpus, storage) 的构建方式。
Experiment = GraphQAService.from_corpus

if __name__ == "__main__":
    main()
