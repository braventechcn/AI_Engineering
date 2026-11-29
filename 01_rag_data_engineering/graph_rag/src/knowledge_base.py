"""监听语料变化，在完整索引就绪后切换问答服务。"""

from threading import Event, Lock, Thread
from time import time

from .loaders import fingerprints


class IndexNotReadyError(RuntimeError):
    """知识库暂时没有可供查询的索引版本。"""


class KnowledgeBase:
    """管理后台重建及当前可查询的版本，一次查询持有同一个问答服务。"""

    def __init__(self, corpus, storage, interval, factory):
        """
        记录语料与索引目录，并准备接收更新通知的后台线程

        Params:
            corpus: 知识库的源文件目录
            storage: 保存知识库索引的父目录
            interval: 相邻两次后台检查之间的秒数
            factory: 用语料和存储目录构建问答服务的可调用对象
        """
        self._corpus = corpus
        self._storage = storage
        self._interval = interval
        self._build_service = factory
        self._lock = Lock()
        self._wake = Event()
        self._stop = Event()
        self._worker = Thread(target=self._watch, name="rag-reindex", daemon=True)
        self._active_service = None
        self._indexed_files = None
        self._state = "starting"
        self._error = None
        self._checked_at = None

    def start(self):
        """创建语料目录并启动监听线程，线程先检查一次语料，再等待定时或主动更新"""
        self._corpus.mkdir(parents=True, exist_ok=True)
        self._worker.start()

    def close(self):
        """唤醒后台线程并等待它退出，正在执行的构建会先完成"""
        self._stop.set()
        self._wake.set()
        self._worker.join()

    def request_reindex(self):
        """唤醒后台监听线程，安排一次文本索引和关系图的更新检查"""
        self._wake.set()

    def _refresh(self):
        """
        比较文件指纹并在语料稳定后一次发布完整服务

        Description:
            锁外更新文本和图，构建期间文件再次变化时重新安排检查，失败后旧服务继续响应查询
        """
        # Step 1  比较文件指纹，语料相同时直接沿用当前状态
        files = fingerprints(self._corpus, allow_empty=True)
        with self._lock:
            self._checked_at = time()
            if files == self._indexed_files:
                self._state = "ready" if self._active_service else "empty"
                self._error = None
                return
            self._state = "indexing"
            self._error = None

        # Step 2  在锁外准备同时持有文本索引与图的候选服务
        candidate = self._build_service(self._corpus, self._storage) if files else None
        if (candidate is not None and candidate.indexed_files != files) or fingerprints(
            self._corpus, allow_empty=True
        ) != files:
            self._wake.set()
            return
        with self._lock:
            # Step 3  指纹复核通过后一次替换服务，进行中的请求仍持有旧实例
            self._active_service = candidate
            self._indexed_files = files
            self._state = "ready" if candidate else "empty"

    def _watch(self):
        """失败时记录错误类型并在下次检查重试，已发布的服务继续处理查询"""
        while not self._stop.is_set():
            self._wake.clear()
            try:
                self._refresh()
            except Exception as exc:
                with self._lock:
                    self._state, self._error = "error", type(exc).__name__
            if not self._stop.is_set():
                self._wake.wait(self._interval)

    def get_query_service(self):
        """
        返回当前可用的问答服务，调用方持有它直到本次查询结束

        Returns:
            本次查询持有的服务实例，尚无可用版本时抛出 IndexNotReadyError
        """
        with self._lock:
            if self._active_service is None:
                raise IndexNotReadyError(f"知识库暂不可查询（{self._state}）")
            return self._active_service

    def list_documents(self):
        """
        列出当前已发布索引所用的文档

        Returns:
            按路径排序的已发布来源列表
        """
        with self._lock:
            return sorted(self._indexed_files or {})

    def status(self):
        """
        报告最近一次检查以及当前可供查询的版本与条目数

        Returns:
            当前服务状态字典
        """
        with self._lock:
            settings = self._active_service.settings if self._active_service else {}
            return dict(
                state=self._state,
                serving=self._active_service is not None,
                revision=settings.get("index_revision"),
                documents=len(self._indexed_files or {}),
                nodes=settings.get("nodes", 0),
                index_settings=settings.get("index_spec", {}),
                edges=settings.get("edges", 0),
                last_check_unix=self._checked_at,
                poll_seconds=self._interval,
                error=self._error,
            )
