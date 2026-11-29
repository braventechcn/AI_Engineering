"""SQLite 订单、退款、发票和会话存储。金额一律使用整数分。"""

import json
import sqlite3
import time
from contextlib import contextmanager
from copy import deepcopy
from functools import wraps
from pathlib import Path
from threading import Lock
from uuid import uuid4


def _observe_tool(method):
    """以对话工具的调用为单位统计次数和最终失败数，重试属于同一次调用。"""

    @wraps(method)
    def observed(store, *args, **kwargs):
        """记录一次工具调用，在最后一次尝试抛错时计为失败。"""
        with store._metrics_lock:
            store._metrics[method.__name__]["calls"] += 1
        try:
            return method(store, *args, **kwargs)
        except Exception:
            with store._metrics_lock:
                store._metrics[method.__name__]["failures"] += 1
            raise

    return observed


class OrderStore:
    """从合成订单初始化数据库，将办理记录与原始 JSON 语料分开保存。"""

    def __init__(self, db_path: Path, seed_path: Path, *, monotonic=time.monotonic):
        """创建业务表、装入新增演示订单并初始化本进程的缓存与计数器。"""
        self.path = Path(db_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._time = monotonic
        self._metrics = {
            name: {"calls": 0, "failures": 0}
            for name in ("query_order", "submit_refund", "issue_invoice")
        }
        self._metrics_lock = Lock()
        self._cache = {}
        self._cache_lock = Lock()
        orders = json.loads(Path(seed_path).read_text(encoding="utf-8"))
        with self.connection() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS orders (
                    order_id TEXT PRIMARY KEY, user_id TEXT NOT NULL, ordered_on TEXT NOT NULL,
                    status TEXT NOT NULL, logistics TEXT NOT NULL, amount_cents INTEGER NOT NULL,
                    items TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS refunds (
                    order_id TEXT PRIMARY KEY REFERENCES orders, refund_id TEXT UNIQUE NOT NULL,
                    reason TEXT NOT NULL, amount_cents INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS invoices (
                    order_id TEXT PRIMARY KEY REFERENCES orders, invoice_id TEXT UNIQUE NOT NULL,
                    title TEXT NOT NULL, payload TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY, user_id TEXT NOT NULL, runtime_version TEXT NOT NULL,
                    state TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS turns (
                    session_id TEXT NOT NULL REFERENCES sessions, request_id TEXT NOT NULL,
                    message TEXT NOT NULL, result TEXT NOT NULL, PRIMARY KEY(session_id,request_id)
                );
            """)
            with db:
                db.executemany(
                    """
                    INSERT OR IGNORE INTO orders VALUES (:order_id,:user_id,:ordered_on,
                        :status,:logistics,:amount_cents,:items)
                """,
                    (
                        {**row, "items": json.dumps(row["items"], ensure_ascii=False)}
                        for row in orders
                    ),
                )

    def tool_metrics(self):
        """查询进程内计数；响应只含工具名和计数。"""
        with self._metrics_lock:
            return {name: counter.copy() for name, counter in self._metrics.items()}

    @contextmanager
    def connection(self):
        """每次操作使用独立连接，异常回滚，提交边界由办理流程控制。"""
        db = sqlite3.connect(self.path, timeout=5)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        try:
            yield db
        finally:
            db.close()

    def _read_order(self, db, user_id, order_id):
        """订单的归属检查在数据库查询中完成，防止读取其他客户的数据。"""
        row = db.execute(
            "SELECT * FROM orders WHERE user_id=? AND order_id=?", (user_id, order_id)
        ).fetchone()
        if row is None:
            return None
        return {**dict(row), "items": json.loads(row["items"])}

    @_observe_tool
    def query_order(self, db, user_id, order_id):
        """按客户与订单缓存五分钟；短暂的数据库或网络错误最多重试三次。"""
        key = (user_id, order_id)
        with self._cache_lock:
            cached = self._cache.get(key)
            if cached and self._time() < cached[0]:
                return deepcopy(cached[1])
        for attempt in range(4):
            try:
                order = self._read_order(db, user_id, order_id)
                break
            except (TimeoutError, ConnectionError, sqlite3.OperationalError) as exc:
                temporary = not isinstance(exc, sqlite3.OperationalError) or any(
                    msg in str(exc).lower() for msg in ("locked", "busy", "interrupted")
                )
                if not temporary or attempt == 3:
                    raise
                time.sleep(0.02 * 2**attempt)
        if order is not None:
            with self._cache_lock:
                self._cache[key] = (self._time() + 300, deepcopy(order))
        return order

    @_observe_tool
    def submit_refund(self, db, user_id, order_id, reason):
        """受理退款申请；重复提交同一订单只返回同一笔受理记录。"""
        order = self._read_order(db, user_id, order_id)
        if not order or order["status"] == "已取消":
            raise ValueError("该订单不可申请退款。")
        db.execute(
            "INSERT OR IGNORE INTO refunds VALUES (?,?,?,?)",
            (order_id, "RF-" + uuid4().hex[:14], reason, order["amount_cents"]),
        )
        row = db.execute(
            "SELECT * FROM refunds WHERE order_id=?", (order_id,)
        ).fetchone()
        return {**dict(row), "status": "待审核"}

    @_observe_tool
    def issue_invoice(self, db, user_id, order_id, title, plugin):
        """调用会话绑定的发票插件，成功开具的票据按订单唯一保存。"""
        order = self._read_order(db, user_id, order_id)
        if not order or order["status"] == "已取消":
            raise ValueError("该订单不可开具发票。")
        existing = db.execute(
            "SELECT title,payload FROM invoices WHERE order_id=?", (order_id,)
        ).fetchone()
        if existing:
            if existing["title"] != title:
                raise ValueError("该订单已按其他抬头开票，请联系人工修改。")
            return json.loads(existing["payload"])
        payload = dict(plugin(order, title))
        invoice_id = "INV-" + uuid4().hex[:14]
        payload.update(
            invoice_id=invoice_id,
            title=title,
            order_id=order_id,
            amount_cents=order["amount_cents"],
        )
        db.execute(
            "INSERT INTO invoices VALUES (?,?,?,?)",
            (order_id, invoice_id, title, json.dumps(payload, ensure_ascii=False)),
        )
        return payload
