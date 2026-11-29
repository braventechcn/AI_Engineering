"""监听语料变化，在完整索引就绪后切换问答服务。"""

from threading import Event, Lock, Thread
from time import time

from .loaders import fingerprints


class IndexNotReadyError(RuntimeError):
    """知识库暂时没有可供查询的索引版本。"""


class IndexSettingsConflictError(ValueError):
    """更改当前索引的配置需要显式请求全量重建。"""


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
        self._pending_options = None
        self._state = "starting"
        self._error = None
        self._checked_at = None

    def start(self):
        """
        创建语料目录并启动监听线程，线程先检查一次语料，再等待定时或主动更新
        """
        self._corpus.mkdir(parents=True, exist_ok=True)
        self._worker.start()

    def close(self):
        """
        唤醒后台线程并等待它退出，正在执行的构建会先完成
        """
        self._stop.set()
        self._wake.set()
        self._worker.join()

    def request_reindex(self):
        """
        通知后台线程立即检查内容，保留正在等待应用的索引配置
        """
        self._wake.set()

    def update_index_settings(
        self, *, chunk_size, overlap, embedding_provider=None, rebuild=False
    ):
        """
        验证切分与向量配置，将同一份配置保留到成功发布为止

        Params:
            chunk_size: 每个节点的 token 预算，包含标题和适用条件
            overlap: 同一文档内相邻片段可重复的 token 数上限
            embedding_provider: 建库或复用索引时选择的向量模型渠道
            rebuild: 是否显式重新计算全部节点向量
        """
        with self._lock:
            spec = (
                self._active_service.settings["index_spec"]
                if self._active_service
                else {}
            )
            if (
                spec
                and not rebuild
                and (
                    chunk_size != spec["chunk_size"]
                    or overlap != spec["overlap"]
                    or embedding_provider not in (None, spec["embedding"]["provider"])
                )
            ):
                raise IndexSettingsConflictError("配置已变化，请勾选重新计算全部向量")
            self._pending_options = dict(
                chunk_size=chunk_size,
                overlap=overlap,
                embedding_provider=embedding_provider,
                rebuild=rebuild,
            )
        self.request_reindex()

    def _refresh(self):
        """
        在锁外构建，校验文件指纹后一次发布完整的问答服务

        Description:
            构建期间若又收到更新请求，就唤醒线程再检查一次，使较旧的请求不会覆盖新配置
        """
        # Step 1  读取语料指纹并检查是否有待应用的配置
        files = fingerprints(self._corpus, allow_empty=True)
        with self._lock:
            self._checked_at = time()
            options = self._pending_options
            if files == self._indexed_files and (not files or options is None):
                self._state = "ready" if self._active_service else "empty"
                self._error = None
                return
            self._state = "indexing"
            self._error = None

        # Step 2  在锁外构建候选服务，旧服务可继续响应查询
        candidate = (
            self._build_service(self._corpus, self._storage, **(options or {}))
            if files
            else None
        )
        if (candidate is not None and candidate.indexed_files != files) or fingerprints(
            self._corpus, allow_empty=True
        ) != files:
            self._wake.set()
            return
        with self._lock:
            # 构建期间可能收到另一份配置，较旧的请求不能覆盖新请求。
            # Step 3  再次确认配置，发布与本次语料匹配的服务
            if options is not self._pending_options:
                self._wake.set()
                return
            if files:
                self._pending_options = None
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
