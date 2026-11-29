"""狼人杀对局与回放 API。观众按公开事件浏览，仅在终局后开放身份揭晓。"""

import json
import secrets
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from filelock import FileLock, Timeout
from pydantic import BaseModel, ConfigDict, Field

from src.evaluation import (
    cached_evaluation,
    compare_memory,
    freeze_day_two,
    public_evaluation,
)
from src.evidence import read_game_evidence
from src.game import GameBusyError, WerewolfGame
from src.model_client import (
    ModelConfig,
    ModelConfigurationError,
    ModelDecisionError,
    StructuredChatClient,
)
from src.players import PlayerAgent
from src.replays import (
    DATA_DIR,
    read_public_comparison,
    read_public_replay,
    summarize_usage,
    validate_game_id,
    write_json,
)


class GameRequest(BaseModel):
    """开局时固定玩家渠道、阵容、记忆策略和发牌种子。"""

    model_config = ConfigDict(extra="forbid")
    mode: Literal["teaching", "standard"] = "teaching"
    roles: list[Literal["seer", "witch", "hunter"]] = Field(
        default_factory=list, max_length=3
    )
    seed: int | None = Field(default=None, strict=True)
    rag_enabled: bool = Field(default=True, strict=True)
    provider: Literal["local", "glm", "deepseek"] = "local"


class AdvanceRequest(BaseModel):
    """只有与当前公开事件相符的点击才会推进牌局。"""

    model_config = ConfigDict(extra="forbid")
    cursor: str = Field(pattern=r"^E[0-9]{4,}$", max_length=20)


def create_app(data_dir: Path = DATA_DIR, storage_dir: Path | None = None) -> FastAPI:
    """使用指定的回放目录创建 API，支持临时测试目录。"""
    app = FastAPI(title="AutoGen 狼人杀回放", version="1.0")

    storage = storage_dir or (
        Path(__file__).resolve().parent / "storage"
        if data_dir == DATA_DIR
        else data_dir / "storage"
    )

    @lru_cache(maxsize=1)
    def live_engine() -> WerewolfGame:
        """延迟打开用于创建、读取与导出的本地对局库。"""
        return WerewolfGame(storage, PlayerAgent())

    def publish_finished(public: dict) -> None:
        """终局后原子发布回放；中断后可再次请求同一状态以补齐归档。"""
        if public["phase"] != "finished":
            return
        game_id = public["game_id"]
        archive = data_dir / "replays" / game_id
        if (archive / "public.json").is_file():
            return
        referee = live_engine().export_replay(game_id, public=False)
        write_json(archive / "referee.json", referee)
        metrics = summarize_usage(referee)
        settings = live_engine().get_game(game_id)["settings"]
        metrics.update(
            created_at=settings["created_at"],
            provider=settings.get("provider", "local"),
            player_model=settings.get("model") or "scripted",
            rag_enabled=settings.get("rag_enabled", True),
        )
        write_json(archive / "metrics.json", metrics)
        write_json(archive / "public.json", public)

    def with_cursor(public: dict, settings: dict) -> dict:
        """将公开事件指针和本局不可变设置交给现场页面。"""
        return {
            **public,
            "cursor": public["events"][-1]["id"],
            "rag_enabled": settings.get("rag_enabled", True),
            "provider": settings.get("provider", "local"),
            "player_model": settings.get("model") or "scripted",
        }

    @app.get("/v1/models")
    def list_models() -> list[dict]:
        """列出可选择的本机渠道与配置模型，无需向服务商发请求。"""
        models = [{"provider": "local", "model": "scripted", "available": True}]
        for provider in ("glm", "deepseek"):
            config = ModelConfig.from_env(provider)
            models.append(
                {
                    "provider": provider,
                    "model": config.model,
                    "available": bool(config.api_key),
                }
            )
        return models

    @app.post("/v1/games", status_code=201)
    def start_game(request: GameRequest) -> dict:
        """发牌并保存首夜开局状态，等待主持人推进。"""
        seed = request.seed if request.seed is not None else secrets.randbits(63)
        model = "scripted"
        if request.provider != "local":
            config = ModelConfig.from_env(request.provider)
            try:
                config.require_key()
            except ModelConfigurationError as error:
                raise HTTPException(503, str(error)) from None
            model = config.model
        settings = {
            "interactive": True,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "mode": request.mode,
            "seed": seed,
            "special_roles": request.roles,
            "provider": request.provider,
            "model": model,
            "rag_enabled": request.rag_enabled,
            "rates": None,
        }
        try:
            state = live_engine().create_game(
                request.mode,
                seed,
                special_roles=request.roles,
                settings=settings,
            )
        except ValueError as error:
            raise HTTPException(422, str(error)) from error
        return {"game_id": state["game_id"]}

    @app.get("/v1/games/live")
    def list_live_games() -> list[dict]:
        """列出可在本机恢复的进行中牌局，只公布已发布边界的游戏日。"""
        return [
            {
                **{
                    key: game[key]
                    for key in (
                        "game_id",
                        "mode",
                        "day",
                        "created_at",
                        "special_roles",
                        "provider",
                        "player_model",
                    )
                },
                "saved_at": None,
            }
            for game in live_engine().store.list_active()
        ]

    @app.get("/v1/games/{game_id}/state")
    def game_state(game_id: str) -> dict:
        """公开最近一次完整公告，刷新不会执行玩家行动。"""
        try:
            validate_game_id(game_id)
            public = live_engine().get_public_state(game_id)
            settings = live_engine().get_game(game_id)["settings"]
        except (ValueError, KeyError) as error:
            raise HTTPException(404, "找不到现场牌局") from error
        publish_finished(public)
        return with_cursor(public, settings)

    @app.post("/v1/games/{game_id}/advance")
    async def advance_game(game_id: str, request: AdvanceRequest) -> dict:
        """推进至下一次公开公告，过期游标返回已发布状态。"""
        try:
            validate_game_id(game_id)
        except ValueError as error:
            raise HTTPException(404, "找不到现场牌局") from error
        client = None
        try:
            state = live_engine().get_game(game_id)
            turn = state["public_turn"]
            settings = state["settings"]
            # 重复提交只读上一份公告，即使原渠道当前不可用也能恢复画面。
            if turn["phase"] == "finished" or turn["cursor"] != request.cursor:
                return game_state(game_id)
            provider = settings.get("provider", "local")
            if provider != "local":
                client = StructuredChatClient.from_env(provider, settings["model"])
            engine = WerewolfGame(
                storage,
                PlayerAgent(client, rag_enabled=settings.get("rag_enabled", True)),
            )
            public = await engine.advance_public(game_id, request.cursor)
        except KeyError as error:
            raise HTTPException(404, "找不到现场牌局") from error
        except GameBusyError as error:
            raise HTTPException(409, "本局正在推进，请刷新牌桌") from error
        except ModelConfigurationError as error:
            raise HTTPException(503, str(error)) from None
        except ModelDecisionError:
            raise HTTPException(
                502, "玩家模型本次未能返回合法动作。原局进度已保存，可用同一按钮重试。"
            ) from None
        finally:
            if client is not None:
                await client.aclose()
        publish_finished(public)
        return with_cursor(public, settings)

    def get_public_game(game_id: str) -> dict:
        """验证编号并取得可以展示给旁观者的事件。"""
        try:
            return read_public_replay(data_dir, game_id)
        except (FileNotFoundError, ValueError, KeyError) as exc:
            raise HTTPException(404, "找不到可用的公开回放") from exc

    def archived_or_live(game_id: str) -> dict:
        """优先读已发布回放，正在进行的牌局读取最近公开边界。"""
        try:
            validate_game_id(game_id)
        except ValueError as error:
            raise HTTPException(404, "找不到对局") from error
        if (data_dir / "replays" / game_id / "public.json").is_file():
            return get_public_game(game_id)
        return game_state(game_id)

    @app.get("/health")
    def health() -> dict:
        """报告 API 的运行状态。"""
        return {"status": "ok"}

    @app.get("/v1/comparisons")
    def list_comparisons() -> list[dict]:
        """列出可用的首轮对照，仅发布汇总计数和隔离检查结果。"""
        comparisons = []
        for path in sorted((data_dir / "comparisons").glob("*/comparison.json")):
            try:
                comparisons.append(read_public_comparison(data_dir, path.parent.name))
            except (OSError, ValueError, KeyError, TypeError):
                continue
        return comparisons

    @app.get("/v1/games")
    def list_games() -> list[dict]:
        """列出已完整导出的对局摘要。"""
        games = []
        for path in (data_dir / "replays").glob("*/public.json"):
            try:
                game = read_public_replay(data_dir, path.parent.name)
            except (OSError, ValueError, KeyError):
                continue
            # 旧回放的开局公告已声明特殊身份配置，不需要打开含座位身份的裁判记录。
            opening = next(
                (e["text"] for e in game["events"] if e["kind"] == "game_opened"), ""
            )
            special_roles = [
                key
                for key, label in (
                    ("seer", "预言家"),
                    ("witch", "女巫"),
                    ("hunter", "猎人"),
                )
                if label in opening
            ]
            try:
                metrics = json.loads(
                    (path.parent / "metrics.json").read_text(encoding="utf-8")
                )
                sources = [
                    key.split("/", 1)
                    for key, count in metrics.get("provider_calls", {}).items()
                    if count and "/" in key
                ]
                models = [model for _, model in sources]
                provider = metrics.get("provider") or (
                    "local"
                    if metrics.get("model_calls") == 0
                    else " / ".join(dict.fromkeys(source for source, _ in sources))
                    or None
                )
                player_model = metrics.get("player_model") or (
                    "scripted"
                    if metrics.get("model_calls") == 0
                    else " / ".join(models) or None
                )
                stamp = metrics.get("created_at")
                created_at = (
                    datetime.fromisoformat(stamp).isoformat() if stamp else None
                )
            except (OSError, ValueError, TypeError, AttributeError):
                created_at = None
                player_model = None
                provider = None
            games.append(
                {
                    **{key: game[key] for key in ("game_id", "mode", "day", "winner")},
                    "special_roles": special_roles,
                    "player_model": player_model,
                    "provider": provider,
                    "created_at": created_at,
                    "saved_at": datetime.fromtimestamp(
                        path.stat().st_mtime, timezone.utc
                    ).isoformat(),
                }
            )
        return sorted(
            games, key=lambda game: (game["saved_at"], game["game_id"]), reverse=True
        )

    @app.get("/v1/games/{game_id}/replay")
    def get_replay(game_id: str) -> dict:
        """按发生顺序读取公开回放。"""
        return get_public_game(game_id)

    @app.get("/v1/games/{game_id}/roles")
    def reveal_roles(game_id: str) -> dict:
        """公开终局之后展示席位身份；从本机裁判存档仅投影身份名单。"""
        game = archived_or_live(game_id)
        if (
            game["phase"] != "finished"
            or game["winner"] not in ("wolves", "villagers")
            or not any(e["kind"] == "game_over" for e in game["events"])
        ):
            raise HTTPException(409, "本局尚未公开终局")
        try:
            path = data_dir / "replays" / validate_game_id(game_id) / "referee.json"
            referee = json.loads(path.read_text(encoding="utf-8"))
            if (
                referee["game_id"] != game_id
                or referee["visibility"] != "referee"
                or referee["phase"] != "finished"
                or referee["winner"] != game["winner"]
            ):
                raise ValueError("裁判存档与公开终局不一致")
            seats = {p["seat"] for p in game["players"]}
            roles = [{"seat": p["seat"], "role": p["role"]} for p in referee["players"]]
            if (
                len(roles) != len(seats)
                or {p["seat"] for p in roles} != seats
                or any(
                    type(p["seat"]) is not int
                    or p["role"] not in ("villager", "wolf", "seer", "witch", "hunter")
                    for p in roles
                )
            ):
                raise ValueError("身份名单与公开席位不匹配")
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise HTTPException(404, "找不到本局完整身份名单") from error
        return {"players": roles}

    @app.get("/v1/games/{game_id}/metrics")
    def get_metrics(game_id: str) -> dict:
        """仅公开汇总用量，裁判模型输入保存在本机。"""
        get_public_game(game_id)
        path = data_dir / "replays" / validate_game_id(game_id) / "metrics.json"
        if not path.is_file():
            raise HTTPException(404, "暂无用量记录")
        return json.loads(path.read_text(encoding="utf-8"))

    def finished_game(game_id: str) -> dict:
        """仅使用有公开终局的对局，对进行中的牌桌返回可解释的冲突状态。"""
        game = archived_or_live(game_id)
        if (
            game["phase"] != "finished"
            or not game["events"]
            or game["events"][-1]["kind"] != "game_over"
        ):
            raise HTTPException(409, "本局尚未结束，赛后记录将在公开终局后开放")
        return game

    @app.get("/v1/games/{game_id}/evidence")
    def get_evidence(game_id: str) -> dict:
        """仅在终局后展示本场已接受行动实际使用的公开发言证据。"""
        public = finished_game(game_id)
        try:
            return read_game_evidence(data_dir, public)
        except (OSError, ValueError, KeyError, TypeError):
            raise HTTPException(404, "找不到本局可核验的行动证据") from None

    @app.get("/v1/games/{game_id}/evaluation")
    def get_evaluation(game_id: str) -> dict:
        """读取当前牌局的既有评估，不触发新的发言。"""
        result = cached_evaluation(data_dir, finished_game(game_id))
        if result is None:
            raise HTTPException(404, "本局暂未进行 RAG 对照")
        return result

    @app.post("/v1/games/{game_id}/evaluation")
    async def evaluate_game(game_id: str) -> dict:
        """从本局的第二天真实视图生成同预算的本地对照，按局缓存结果。"""
        public = finished_game(game_id)
        existing = cached_evaluation(data_dir, public)
        if existing is not None:
            return existing
        directory = data_dir / "evaluation" / game_id
        directory.mkdir(parents=True, exist_ok=True)
        try:
            with FileLock(directory / "evaluation.lock", timeout=0):
                existing = cached_evaluation(data_dir, public)
                if existing is not None:
                    return existing
                archive = data_dir / "replays" / game_id / "referee.json"
                try:
                    referee = json.loads(archive.read_text(encoding="utf-8"))
                    if (
                        referee["game_id"] != game_id
                        or referee["phase"] != "finished"
                        or referee["visibility"] != "referee"
                        or referee["winner"] != public["winner"]
                    ):
                        raise ValueError("裁判档案与公开对局不符")
                    scene = freeze_day_two(referee)
                    if scene["view"]["game_id"] != game_id:
                        raise ValueError("发言场景与本局不符")
                except (OSError, ValueError, KeyError, TypeError) as error:
                    raise HTTPException(
                        422, "本局缺少可核验的第二天村民发言及首日发言、选票对"
                    ) from error
                report = await compare_memory(scene, client=None, budget=420)
                result = public_evaluation(public, scene, report)
                write_json(directory / "day2_scene.json", scene)
                write_json(directory / "rag_comparison.json", report)
                return result
        except Timeout as error:
            raise HTTPException(409, "本局的 RAG 对照正在生成") from error

    return app


app = create_app()
