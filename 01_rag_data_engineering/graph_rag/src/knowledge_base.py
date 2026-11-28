"""监听语料变化，在完整索引就绪后切换问答服务。"""

from threading import Event, Lock, Thread
from time import time

from .loaders import fingerprints


class IndexNotReadyError(RuntimeError):
    """知识库暂时没有可供查询的索引版本。"""


class KnowledgeBase:
    """管理后台重建及当前可查询的版本，一次查询持有同一个问答服务。"""

    def __init__(self, corpus, storage, interval, factory):
        """factory 读取语料并返回绑定了索引版本的问答服务。"""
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
        """启动时立即检查语料，随后定期检查或响应更新请求。"""
        self._corpus.mkdir(parents=True, exist_ok=True)
        self._worker.start()

    def close(self):
        """唤醒后台线程并等待在途构建结束。"""
        self._stop.set()
        self._wake.set()
        self._worker.join()

    def request_reindex(self):
        """安排一次文件检查，监听线程串行完成文本索引和关系图的构建。"""
        self._wake.set()

    def _refresh(self):
        """在锁外构建，校验文件指纹后一次发布完整的问答服务。"""
        files = fingerprints(self._corpus, allow_empty=True)
        with self._lock:
            self._checked_at = time()
            if files == self._indexed_files:
                self._state = "ready" if self._active_service else "empty"
                self._error = None
                return
            self._state = "indexing"
            self._error = None

        candidate = self._build_service(self._corpus, self._storage) if files else None
        if (candidate is not None and candidate.indexed_files != files) or fingerprints(
            self._corpus, allow_empty=True
        ) != files:
            self._wake.set()
            return
        with self._lock:
            self._active_service = candidate
            self._indexed_files = files
            self._state = "ready" if candidate else "empty"

    def _watch(self):
        """失败时记录错误类型并在下次检查重试，已发布的服务继续处理查询。"""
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
        """返回当前可用的问答服务，调用方持有它直到本次查询结束。"""
        with self._lock:
            if self._active_service is None:
                raise IndexNotReadyError(f"知识库暂不可查询（{self._state}）")
            return self._active_service

    def list_documents(self):
        """列出当前已发布索引所用的文档。"""
        with self._lock:
            return sorted(self._indexed_files or {})

    def status(self):
        """报告最近一次检查以及当前可供查询的版本与条目数。"""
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
