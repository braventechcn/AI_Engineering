"""LangGraph 游戏流程与 SQLite 行动级持久化。"""

import hashlib
import json
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Literal, Protocol, TypedDict
from uuid import uuid4

from filelock import FileLock, Timeout
from langgraph.graph import END, START, StateGraph

from .moderator import Moderator
from .schemas import ActionKind, AgentDecision, PlayerView


class DecisionMaker(Protocol):
    """主持人只通过席位视角和合法目标请求一次玩家行动。"""

    async def decide(
        self, view: PlayerView, kind: ActionKind, legal_targets: list[int]
    ) -> AgentDecision:
        """提交行动提案及裁判可见的调用记录。"""
        ...


class GameBusyError(RuntimeError):
    """同一对局已有写入者。"""


class GameStore:
    """在同一事务里写入行动、事件和下一步游标。"""

    def __init__(self, directory: Path) -> None:
        """创建游戏数据库及每局并发运行所需的锁目录。"""
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.database = self.directory / "games.sqlite3"
        with closing(sqlite3.connect(self.database)) as db, db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute(
                "CREATE TABLE IF NOT EXISTS games (id TEXT PRIMARY KEY, state TEXT NOT NULL)"
            )

    def save(self, game: dict, *, create: bool = False) -> None:
        """原子地新建对局或保存既有对局，禁止同一 ID 重新发牌。"""
        state = json.dumps(game, ensure_ascii=False, separators=(",", ":"))
        with closing(sqlite3.connect(self.database)) as db, db:
            if create:
                try:
                    db.execute(
                        "INSERT INTO games VALUES (?, ?)", (game["game_id"], state)
                    )
                except sqlite3.IntegrityError as error:
                    raise ValueError("对局 ID 已存在") from error
            else:
                result = db.execute(
                    "UPDATE games SET state=? WHERE id=?", (state, game["game_id"])
                )
                if not result.rowcount:
                    raise KeyError(game["game_id"])

    def load(self, game_id: str) -> dict:
        """读取最近一次完整提交，其中包含仅裁判可见的记录。"""
        with closing(sqlite3.connect(self.database)) as db:
            row = db.execute(
                "SELECT state FROM games WHERE id=?", (game_id,)
            ).fetchone()
        if row is None:
            raise KeyError(game_id)
        return json.loads(row[0])

    def list_active(self) -> list[dict]:
        """只列出网页开局且尚未结束的牌桌，从最近公开的进度读取摘要。"""
        query = """
            SELECT id, json_extract(state, '$.mode'),
                   json_extract(state, '$.public_turn.day'),
                   json_extract(state, '$.public_turn.phase'),
                   json_extract(state, '$.settings.created_at'),
                   json_extract(state, '$.special_roles'),
                   coalesce(json_extract(state, '$.settings.provider'), 'local'),
                   coalesce(json_extract(state, '$.settings.model'), 'scripted')
            FROM games
            WHERE json_extract(state, '$.public_turn.phase') <> 'finished'
            ORDER BY rowid DESC
        """
        with closing(sqlite3.connect(self.database)) as db:
            return [
                {
                    "game_id": game_id,
                    "mode": mode,
                    "day": day,
                    "phase": phase,
                    "winner": None,
                    "provider": provider,
                    "player_model": model,
                    "created_at": created_at,
                    "special_roles": json.loads(roles) if roles else [],
                }
                for game_id, mode, day, phase, created_at, roles, provider, model in db.execute(
                    query
                )
            ]

    @contextmanager
    def writer(self, game_id: str):
        """在进程间串行化游标校验、玩家行动与公开发布。"""
        key = hashlib.sha256(game_id.encode()).hexdigest()
        lock = FileLock(self.directory / f"{key}.lock", timeout=0)
        try:
            lock.acquire()
        except Timeout as error:
            raise GameBusyError("该局已有运行者") from error
        try:
            yield
        finally:
            lock.release()


class GameProgress(TypedDict):
    """LangGraph 只接收阶段和游标，身份及私聊仅在节点内部按席位投影。"""

    game_id: str
    phase: str
    remaining: int | None
    public_cursor: str | None


class WerewolfGame:
    """以玩家一次行动或主持人一次结算为恢复边界，完成可持久化对局。"""

    def __init__(self, storage: Path, agent: DecisionMaker) -> None:
        """用条件边将夜晚、天亮、发言、投票和计票连成游戏循环。"""
        self.store = GameStore(storage)
        self.agent = agent
        builder = StateGraph(GameProgress)
        nodes = {
            "night": self._run_player_turn,
            "seer": self._run_player_turn,
            "witch": self._run_player_turn,
            "hunter": self._run_player_turn,
            "dawn": self._announce_dawn,
            "speech": self._run_player_turn,
            "vote": self._run_player_turn,
            "tally": self._resolve_ballot,
        }
        routes = {**{name: name for name in nodes}, "stop": END}
        for name, node in nodes.items():
            builder.add_node(name, node)
            builder.add_conditional_edges(name, self._next_phase, routes)
        builder.add_conditional_edges(START, self._next_phase, routes)
        self.graph = builder.compile()

    @staticmethod
    def _next_phase(progress: GameProgress) -> str:
        """终局或步数耗尽时停止，其余情况路由到数据库已提交的阶段。"""
        return (
            "stop"
            if progress["remaining"] == 0 or progress["phase"] == "finished"
            else progress["phase"]
        )

    def create_game(
        self,
        mode: Literal["teaching", "standard"],
        seed: int,
        game_id: str | None = None,
        *,
        settings: dict | None = None,
        special_roles: tuple[str, ...] | list[str] = (),
    ) -> dict:
        """按模式创建新牌局，保存身份、性格和第一夜的状态。"""
        game = Moderator.create_game(
            mode, seed, game_id or uuid4().hex, special_roles=special_roles
        )
        if settings is not None:
            game["settings"] = settings
            if settings.get("interactive"):
                game["public_turn"] = {}
                Moderator.publish_turn(game)
        self.store.save(game, create=True)
        return game

    def get_game(self, game_id: str) -> dict:
        """读取本地裁判状态，供恢复和离线分析使用。"""
        return self.store.load(game_id)

    def _commit_step(self, progress: GameProgress, game: dict) -> GameProgress:
        """写入已接受的行动及下一席位后再交给下一个图节点。"""
        Moderator.publish_turn(game)
        self.store.save(game)
        remaining = progress["remaining"]
        cursor = progress["public_cursor"]
        if cursor is not None and game["public_turn"]["cursor"] != cursor:
            remaining = 0
        elif remaining is not None:
            remaining -= 1
        return GameProgress(
            game_id=game["game_id"],
            phase=game["phase"],
            remaining=remaining,
            public_cursor=cursor,
        )

    async def _run_player_turn(self, progress: GameProgress) -> GameProgress:
        """只向当前座位发送它的视角；调用失败保留费用和原有游标。"""
        game = self.store.load(progress["game_id"])
        kind = game["phase"]
        seat, targets = Moderator.next_player(game, kind)
        view = Moderator.player_view(game, seat)
        decision = None
        try:
            decision = await self.agent.decide(view, kind, targets)
            Moderator.accept_action(game, view, kind, targets, decision)
        except Exception as error:
            trace = (
                decision.trace
                if decision is not None
                else getattr(error, "trace", None)
            )
            calls = getattr(error, "calls", []) or (trace or {}).get("calls", [])
            game["failed_attempts"].append(
                {
                    "id": f"F{len(game['failed_attempts']) + 1:04d}",
                    "seat": seat,
                    "day": view.day,
                    "phase": view.phase,
                    "kind": kind,
                    "view": view.model_dump(),
                    "legal_targets": targets,
                    "error_type": type(error).__name__,
                    "trace": trace,
                    "calls": calls,
                }
            )
            self.store.save(game)
            raise
        return self._commit_step(progress, game)

    def _announce_dawn(self, progress: GameProgress) -> GameProgress:
        """按已提交的夜间行动进行结算。"""
        game = self.store.load(progress["game_id"])
        Moderator.announce_dawn(game)
        return self._commit_step(progress, game)

    def _resolve_ballot(self, progress: GameProgress) -> GameProgress:
        """按已提交的密封选票进行结算。"""
        game = self.store.load(progress["game_id"])
        Moderator.resolve_votes(game)
        return self._commit_step(progress, game)

    async def run_game(self, game_id: str, max_steps: int | None = None) -> dict:
        """从已提交的位置运行；进程间文件锁防止同一席位被重复执行。"""
        if max_steps is not None and max_steps < 0:
            raise ValueError("max_steps 不能为负数")
        with self.store.writer(game_id):
            return await self._run_locked(self.store.load(game_id), max_steps)

    async def advance_public(self, game_id: str, cursor: str) -> dict:
        """仅当游标仍有效时推进至下一次公开公告，重复请求返回当前牌桌。"""
        with self.store.writer(game_id):
            game = self.store.load(game_id)
            if "public_turn" not in game:
                raise KeyError(game_id)
            if game["phase"] != "finished" and game["public_turn"]["cursor"] == cursor:
                game = await self._run_locked(game, None, public_cursor=cursor)
            return self._export_state(game, public=True)

    async def _run_locked(
        self, game: dict, max_steps: int | None, *, public_cursor: str | None = None
    ) -> dict:
        """执行节点直到终局、给定步数或下一个可发布的公开局面。"""
        progress = GameProgress(
            game_id=game["game_id"],
            phase=game["phase"],
            remaining=max_steps,
            public_cursor=public_cursor,
        )
        await self.graph.ainvoke(progress, config={"recursion_limit": 500})
        return self.store.load(game["game_id"])

    def get_public_state(self, game_id: str) -> dict:
        """从一次 SQLite 读取中取得实时牌桌最近完成发布的局面。"""
        game = self.store.load(game_id)
        if "public_turn" not in game:
            raise KeyError(game_id)
        return self._export_state(game, public=True)

    def export_replay(self, game_id: str, *, public: bool) -> dict:
        """导出观众可见事件，或包含私有行动与实际模型输入的裁判归档。"""
        return self._export_state(self.store.load(game_id), public=public)

    @staticmethod
    def _export_state(game: dict, *, public: bool) -> dict:
        """用同一份状态导出完整记录，或只导出已公开边界以前的事件。"""
        replay = {
            k: game[k]
            for k in (
                "schema_version",
                "game_id",
                "mode",
                "day",
                "phase",
                "winner",
                "alive",
            )
        }
        if not public:
            return {
                **replay,
                "visibility": "referee",
                **{
                    k: game[k]
                    for k in ("seed", "players", "events", "actions", "failed_attempts")
                },
                "failed_calls": [
                    c for a in game["failed_attempts"] for c in a["calls"]
                ],
            }
        public_phase = game["phase"]
        if public_phase in ("seer", "witch"):
            public_phase = "night"
        elif public_phase == "hunter":
            # 猎人是否发动技能尚未公开，观众仍停留在刚才的天亮或计票公告。
            public_phase = "dawn" if game["after_hunter"] == "speech" else "tally"
        replay["phase"] = public_phase
        events = [e for e in game["events"] if e["audience"] is None]
        if turn := game.get("public_turn"):
            replay.update(
                {key: turn[key] for key in ("day", "phase", "alive", "winner")}
            )
            # E 序号只计公开事件，从 1 连续递增。
            events = events[: int(turn["cursor"][1:])]
        return {
            **replay,
            "visibility": "public",
            "players": [
                {"seat": p["seat"], "personality": p["personality"]}
                for p in game["players"]
            ],
            "events": events,
        }
