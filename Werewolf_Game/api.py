"""公开回放的只读 HTTP 接口。裁判记录只供本地离线审计。"""

import json
from pathlib import Path

from fastapi import FastAPI, HTTPException

from src.replays import DATA_DIR, read_public_replay, validate_game_id


def create_app(data_dir: Path = DATA_DIR) -> FastAPI:
    """使用指定的回放目录创建 API，支持临时测试目录。"""
    app = FastAPI(title="狼人杀回放", version="1.0")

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
