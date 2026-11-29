"""发布成对的对话模型和开票插件，为已有会话保存可恢复的运行版本。"""

import json
import logging
import sqlite3
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from pathlib import Path
from threading import Event, Lock, Thread
from time import time

from pydantic import BaseModel, ConfigDict, Field

from .intent_recognition import IntentRecognitionService, create_intent_model

LOG = logging.getLogger(__name__)


class ModelSettings(BaseModel):
    """运行模型只引用服务端凭据的环境变量名，版本库保存可重建的模型配置。"""

    model_config = ConfigDict(extra="forbid")
    provider: str = "local"
    model: str = Field(default="support-v1", min_length=1)
    api_key_env: str | None = None
    base_url_env: str | None = None
    base_url: str | None = None


class ReleaseSettings(BaseModel):
    """热发布的最小单元，插件路径限定为本机插件目录下的 Python 文件。"""

    model_config = ConfigDict(extra="forbid")
    model: ModelSettings = Field(default_factory=ModelSettings)
    invoice_plugin: str | None = Field(
        default=None, pattern=r"^[A-Za-z][A-Za-z0-9_-]*\.py$"
    )


class ReleaseError(RuntimeError):
    """候选版本未通过发布检查，异常可安全显示给管理端。"""


class NoActiveReleaseError(RuntimeError):
    """尚无可用于创建会话的运行版本。"""


@dataclass(frozen=True)
class ServiceRelease:
    """一次成功发布的模型对象和插件函数。每个会话绑定此版本的标识。"""

    version: str
    intent_service: IntentRecognitionService
    invoice_plugin: Callable[[dict, str], dict] | None

    def issue_invoice(self, order: dict, title: str) -> dict:
        """调用本次会话绑定的开票实现，交由订单服务持久化。"""
        if self.invoice_plugin is None:
            raise ValueError("当前会话版本尚未启用开票服务")
        invoice = self.invoice_plugin(order, title)
        if not isinstance(invoice, dict) or invoice.get("title") != title.strip():
            raise ValueError("发票插件返回的抬头与请求不一致")
        if invoice.get("amount_cents") != order["amount_cents"]:
            raise ValueError("发票金额与订单不一致")
        return invoice


class ReleaseManager:
    """后台检查运行配置。验证和持久化结束后一次切换，新旧会话可同时运行。"""

    def __init__(self, directory: Path, poll_seconds: float = 2.0):
        """创建运行目录、版本表及首次部署的本地配置。"""
        if poll_seconds < 0.05:
            raise ValueError("轮询间隔至少为 0.05 秒")
        self.directory = Path(directory).resolve()
        self.directory.mkdir(parents=True, exist_ok=True)
        self.config_file = self.directory / "runtime.json"
        self.plugin_dir = self.directory / "plugins"
        self.plugin_dir.mkdir(exist_ok=True)
        self.database = self.directory / "runtime.sqlite3"
        self._poll = poll_seconds
        self._stop = Event()
        self._worker = Thread(
            target=self._watch_for_changes, name="customer-runtime", daemon=True
        )
        self._publish_lock = Lock()
        self._state_lock = Lock()
        self._cache: dict[str, ServiceRelease] = {}
        self._last_error: str | None = None
        self._ready = False
        self._successes = self._failures = 0
        with closing(sqlite3.connect(self.database)) as db, db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS releases (
                    version TEXT PRIMARY KEY, settings TEXT NOT NULL, source BLOB,
                    created REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS deployment (
                    id INTEGER PRIMARY KEY CHECK(id=1), version TEXT NOT NULL,
                    observed_version TEXT NOT NULL
                );
            """)
            row = db.execute(
                "SELECT version, observed_version FROM deployment WHERE id=1"
            ).fetchone()
        self._active = row[0] if row else None
        self._observed = row[1] if row else None
        if not row:
            template = self.plugin_dir / "invoice.py"
            if not template.exists():
                template.write_bytes(
                    (Path(__file__).parent / "plugins" / "invoice.py").read_bytes()
                )
            if not self.config_file.exists():
                self.config_file.write_text(
                    ReleaseSettings().model_dump_json(indent=2) + "\n", encoding="utf-8"
                )

    @staticmethod
    def _fingerprint(settings: ReleaseSettings, source: bytes | None) -> str:
        """模型配置和插件源码任一变化都会产生新的版本标识。"""
        encoded = settings.model_dump_json(exclude_none=True).encode()
        return sha256(encoded + b"\0" + (source or b"")).hexdigest()[:20]

    def _read_candidate(self) -> tuple[str, ReleaseSettings, bytes | None]:
        """读取配置和受信任的本地插件文件，将指纹与实际读取的字节绑定。"""
        settings = ReleaseSettings.model_validate_json(self.config_file.read_bytes())
        source = None
        if settings.invoice_plugin:
            plugin = self.plugin_dir / settings.invoice_plugin
            if plugin.is_symlink() or plugin.resolve().parent != self.plugin_dir:
                raise ValueError("无效插件路径")
            source = plugin.read_bytes()
        return self._fingerprint(settings, source), settings, source

    def _build_release(
        self, version: str, settings: ReleaseSettings, source: bytes | None
    ) -> ServiceRelease:
        """使用独立的模块字典加载可信插件，保留旧版本函数和全局变量。"""
        plugin = None
        if source is not None:
            namespace = {"__name__": f"invoice_{version}"}
            exec(
                compile(source, settings.invoice_plugin or "invoice.py", "exec"),
                namespace,
            )
            plugin = namespace.get("issue_invoice")
            if not callable(plugin):
                raise ValueError("发票插件缺少 issue_invoice 方法")
        model = create_intent_model(settings.model.model_dump(exclude_none=True))
        return ServiceRelease(version, IntentRecognitionService(model), plugin)

    def get_release(self, version: str) -> ServiceRelease:
        """从缓存或已发布的源码记录恢复指定版本，支持重启后继续旧会话。"""
        with self._state_lock:
            cached = self._cache.get(version)
        if cached is not None:
            return cached
        with closing(sqlite3.connect(self.database)) as db:
            row = db.execute(
                "SELECT settings, source FROM releases WHERE version=?", (version,)
            ).fetchone()
        if not row:
            raise KeyError(version)
        instance = self._build_release(
            version, ReleaseSettings.model_validate_json(row[0]), row[1]
        )
        with self._state_lock:
            return self._cache.setdefault(version, instance)

    @property
    def current(self) -> ServiceRelease:
        """取得新会话应该绑定的已发布版本。"""
        with self._state_lock:
            version = self._active if self._ready else None
        if not version:
            raise NoActiveReleaseError("尚无可用的运行版本")
        return self.get_release(version)

    def _publish(
        self,
        version: str,
        observed: str,
        release: ServiceRelease,
        settings: ReleaseSettings | None = None,
        source: bytes | None = None,
    ) -> None:
        """在同一事务内落盘版本与活动指针，事务成功后才发布到内存。"""
        with closing(sqlite3.connect(self.database)) as db, db:
            if settings is not None:
                db.execute(
                    "INSERT OR IGNORE INTO releases VALUES(?,?,?,?)",
                    (
                        version,
                        settings.model_dump_json(exclude_none=True),
                        source,
                        time(),
                    ),
                )
            db.execute(
                "INSERT OR REPLACE INTO deployment VALUES(1,?,?)", (version, observed)
            )
        with self._state_lock:
            self._cache[version] = release
            self._active, self._observed = version, observed
            self._ready = True
            self._last_error = None
            self._successes += 1

    def reload(self, *, force: bool = True) -> str:
        """探测候选模型与插件，然后发布。失败时继续处理已发布版本的请求。"""
        with self._publish_lock:
            try:
                version, settings, source = self._read_candidate()
                if not force and version == self._observed and self._active:
                    self.get_release(self._active)
                    with self._state_lock:
                        self._ready, self._last_error = True, None
                    return self._active
                candidate = self._build_release(version, settings, source)
                result = candidate.intent_service.recognize_intent(
                    "查订单", reference_date=date(2026, 3, 1)
                )
                if result.intent != "query_order":
                    raise ValueError("模型未通过订单意图探测")
                if candidate.invoice_plugin is not None:
                    candidate.issue_invoice(
                        {
                            "order_id": "0000000000",
                            "amount_cents": 100,
                            "user_id": "probe",
                            "items": [],
                        },
                        "测试抬头",
                    )
                # 模型探测可能耗时。配置已变时让监听器重新验证最新内容。
                if self._read_candidate()[0] != version:
                    raise ValueError("验证期间部署配置发生变化")
                self._publish(version, version, candidate, settings, source)
                return version
            except Exception as exc:
                # SDK 报错可能含 URL 或凭据，仅公开错误类别。
                message = f"运行版本发布失败（{type(exc).__name__}）"
                with self._state_lock:
                    self._last_error = message
                    self._failures += 1
                LOG.warning("%s", message)
                raise ReleaseError(message) from exc

    def rollback(self, version: str) -> str:
        """手动切换到历史发布；配置内容再次变更前，监听器保留这次选择。"""
        with self._publish_lock:
            release = self.get_release(version)
            try:
                observed = self._read_candidate()[0]
            except (ValueError, OSError):
                observed = self._observed or version
            self._publish(version, observed, release)
            return version

    def start(self) -> None:
        """优先恢复上次已发布版本，再检查磁盘配置并启动后台监听。"""
        if self._active:
            try:
                self.get_release(self._active)
                self._ready = True
            except Exception as exc:
                self._last_error = f"恢复运行版本失败（{type(exc).__name__}）"
        self._reload_if_changed()
        self._worker.start()

    def _reload_if_changed(self) -> None:
        """自动加载失败后保留可用版本，等待下一次检查。"""
        try:
            self.reload(force=False)
        except ReleaseError:
            pass

    def _watch_for_changes(self) -> None:
        """按配置间隔检查运行文件及其引用的插件代码。"""
        while not self._stop.wait(self._poll):
            self._reload_if_changed()

    def close(self) -> None:
        """等待正在进行的发布检查完成，退出监听线程。"""
        self._stop.set()
        self._worker.join()

    def status(self) -> dict:
        """返回活动版本、版本历史、加载结果和监听位置，仅公开非敏感模型字段。"""
        with self._state_lock:
            result = dict(
                active_version=self._active,
                serving=self._ready,
                last_error=self._last_error,
                reloads=self._successes,
                reload_errors=self._failures,
            )
        with closing(sqlite3.connect(self.database)) as db:
            rows = db.execute(
                "SELECT version,settings FROM releases ORDER BY created DESC"
            ).fetchall()
        versions = []
        for version, data in rows:
            config = json.loads(data)
            versions.append(
                dict(
                    version=version,
                    provider=config["model"]["provider"],
                    model=config["model"]["model"],
                    invoice_plugin=config.get("invoice_plugin"),
                )
            )
        return dict(
            **result,
            versions=versions,
            config_path=str(self.config_file),
            plugin_directory=str(self.plugin_dir),
            poll_seconds=self._poll,
        )
