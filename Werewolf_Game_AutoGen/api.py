"""狼人杀对局与回放 API。观众按公开事件浏览，仅在终局后开放身份揭晓。"""

import json
import secrets
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from src.game import WerewolfGame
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
    """本地脚本局的可选阵容和发牌种子。"""

    model_config = ConfigDict(extra="forbid")
    mode: Literal["teaching", "standard"] = "teaching"
    roles: list[Literal["seer", "witch", "hunter"]] = Field(
        default_factory=list, max_length=3
    )
    seed: int | None = Field(default=None, strict=True)


def create_app(data_dir: Path = DATA_DIR, storage_dir: Path | None = None) -> FastAPI:
    """使用指定的回放目录创建 API，支持临时测试目录。"""
    app = FastAPI(title="AutoGen 狼人杀回放", version="1.0")

    storage = storage_dir or (
        Path(__file__).resolve().parent / "storage"
        if data_dir == DATA_DIR
        else data_dir / "storage"
    )

    @app.post("/v1/games", status_code=201)
    async def start_game(request: GameRequest) -> dict:
        """为当前观众新开本地脚本局，按设定阵容跑到胜负并发布回放。"""
        seed = request.seed if request.seed is not None else secrets.randbits(63)
        engine = WerewolfGame(storage, PlayerAgent())
        settings = {
            "mode": request.mode,
            "seed": seed,
            "special_roles": request.roles,
            "provider": "local",
            "model": None,
            "rag_enabled": True,
            "rates": None,
        }
        try:
            state = engine.create_game(
                request.mode,
                seed,
                special_roles=request.roles,
                settings=settings,
            )
        except ValueError as error:
            raise HTTPException(422, str(error)) from error
        game_id = state["game_id"]
        final = await engine.run_game(game_id)
        if final["phase"] != "finished" or not final["winner"]:
            raise RuntimeError("对局尚未完成，无法发布回放")
        archive = data_dir / "replays" / game_id
        referee = engine.export_replay(game_id, public=False)
        write_json(archive / "referee.json", referee)
        write_json(archive / "metrics.json", summarize_usage(referee))
        write_json(archive / "public.json", engine.export_replay(game_id, public=True))
        return {"game_id": game_id}

    def get_public_game(game_id: str) -> dict:
        """验证编号并取得可以展示给旁观者的事件。"""
        try:
            return read_public_replay(data_dir, game_id)
        except (FileNotFoundError, ValueError, KeyError) as exc:
            raise HTTPException(404, "找不到可用的公开回放") from exc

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
            games.append(
                {key: game[key] for key in ("game_id", "mode", "day", "winner")}
            )
        return sorted(
            games,
            key=lambda game: (game["mode"] == "standard", game["game_id"]),
            reverse=True,
        )

    @app.get("/v1/games/{game_id}/replay")
    def get_replay(game_id: str) -> dict:
        """按发生顺序读取公开回放。"""
        return get_public_game(game_id)

    @app.get("/v1/games/{game_id}/roles")
    def reveal_roles(game_id: str) -> dict:
        """公开终局之后展示席位身份；从本机裁判存档仅投影身份名单。"""
        game = get_public_game(game_id)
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

    @app.get("/v1/games/{game_id}/evaluation")
    def get_evaluation(game_id: str) -> dict:
        """展示同一局面的两种发言与公开证据；模型消息仅在裁判存档中查看。"""
        game = get_public_game(game_id)
        directory = data_dir / "evaluation"
        try:
            scene = json.loads(
                (directory / "day2_scene.json").read_text(encoding="utf-8")
            )
            result = json.loads(
                (directory / "rag_comparison.json").read_text(encoding="utf-8")
            )
        except FileNotFoundError as exc:
            raise HTTPException(404, "本局暂未进行 RAG 对照") from exc
        if result["game_id"] != game_id or scene["view"]["game_id"] != game_id:
            raise HTTPException(404, "本局暂未进行 RAG 对照")
        public_events = {event["id"]: event for event in game["events"]}
        labels = scene["labels"]
        evidence = [
            public_events[labels[key]] for key in ("speech_event_id", "vote_event_id")
        ]
        return {
            "day": result["day"],
            "seat": result["seat"],
            "question": scene["question"],
            "model": result["model"],
            "memory_budget": result["memory_budget_chars_per_arm"],
            "evidence": evidence,
            "arms": {
                name: {
                    "text": arm["action"]["text"],
                    "citations": [
                        e for e in arm["action"]["evidence_ids"] if e in public_events
                    ],
                    "metrics": {
                        key: arm["metrics"][key]
                        for key in (
                            "gold_events_in_context",
                            "both_events_cited",
                            "supported_answer",
                        )
                    },
                    "memory_chars": arm["trace"]["memory_chars"],
                }
                for name, arm in result["arms"].items()
            },
        }

    return app


app = create_app()
