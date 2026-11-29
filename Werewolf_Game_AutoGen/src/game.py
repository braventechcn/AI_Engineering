"""使用 AutoGen Core 的主持人和独立座位运行狼人杀。每个接受动作后提交 SQLite。"""

import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Literal
from uuid import uuid4

from autogen_core import AgentId, SingleThreadedAgentRuntime
from filelock import FileLock, Timeout

from .communication import (
    AdvanceGame,
    DecisionMaker,
    ModeratorAgent,
    SeatAgent,
    player_id,
    seat_factory,
)
from .moderator import Moderator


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


class WerewolfGame:
    """用应用级时钟驱动主持人，所有玩家行动与观察均经 AutoGen 运行时传输。"""

    def __init__(self, storage: Path, agent: DecisionMaker) -> None:
        """绑定可恢复的比赛存档与每个独立座位使用的无状态决策实现。"""
        self.store = GameStore(storage)
        self.agent = agent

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
        game["deliveries"] = []
        if settings is not None:
            game["settings"] = settings
        self.store.save(game, create=True)
        return game

    def get_game(self, game_id: str) -> dict:
        """读取本地裁判状态，供恢复和离线分析使用。"""
        return self.store.load(game_id)

    async def run_game(
        self, game_id: str, max_steps: int | None = None, *, rounds: int | None = None
    ) -> dict:
        """从最近一次提交恢复。rounds 为绝对日数上限，包括该日所有复投与结算。"""
        if max_steps is not None and max_steps < 0:
            raise ValueError("max_steps 不能为负数")
        if rounds is not None and rounds < 1:
            raise ValueError("rounds 必须为正数")
        key = hashlib.sha256(game_id.encode()).hexdigest()
        lock = FileLock(self.store.directory / f"{key}.lock", timeout=0)
        try:
            lock.acquire()
        except Timeout as error:
            raise GameBusyError("该局已有运行者") from error
        try:
            game = self.store.load(game_id)
            runtime = SingleThreadedAgentRuntime()
            await ModeratorAgent.register(
                runtime, "moderator", lambda: ModeratorAgent(game)
            )
            for player in game["players"]:
                seat = player["seat"]
                await SeatAgent.register(
                    runtime,
                    player_id(seat, game_id).type,
                    seat_factory(game, seat, self.agent),
                )
            runtime.start()
            try:
                steps = 0
                while (
                    game["phase"] != "finished"
                    and (rounds is None or game["day"] <= rounds)
                    and (max_steps is None or steps < max_steps)
                ):
                    prior_failures = len(game["failed_attempts"])
                    try:
                        await runtime.send_message(
                            AdvanceGame(), AgentId("moderator", game_id)
                        )
                    except Exception:
                        if len(game["failed_attempts"]) > prior_failures:
                            self.store.save(game)
                        raise
                    self.store.save(game)
                    steps += 1
            finally:
                await runtime.stop_when_idle()
                await runtime.close()
            return game
        finally:
            lock.release()

    def export_replay(self, game_id: str, *, public: bool) -> dict:
        """导出观众可见事件，或包含私有行动与实际模型输入的裁判归档。"""
        game = self.store.load(game_id)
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
                    for k in (
                        "seed",
                        "players",
                        "events",
                        "actions",
                        "failed_attempts",
                        "deliveries",
                    )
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
        return {
            **replay,
            "visibility": "public",
            "phase": public_phase,
            "players": [
                {"seat": p["seat"], "personality": p["personality"]}
                for p in game["players"]
            ],
            "events": [e for e in game["events"] if e["audience"] is None],
        }
