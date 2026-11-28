"""兼容已有的 python -m graph_rag.experiment 命令。"""
from .src.main import main
from .src.service import Experiment as Experiment

if __name__ == "__main__":
    main()
