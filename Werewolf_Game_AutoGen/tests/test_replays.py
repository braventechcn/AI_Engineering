"""回放发布边界、原子写入和成本计算回归。"""

import asyncio
import json

import pytest
from fastapi.testclient import TestClient

from api import create_app
from src.game import WerewolfGame
from src.players import PlayerAgent
from src.replays import summarize_usage, write_json


def test_readonly_api_does_not_publish_private_records(tmp_path):
    """公开接口能回放一局，同时拒绝私有导出和误标为公开的文件。"""
    engine = WerewolfGame(tmp_path / "state", PlayerAgent())
    game_id = "example-table"
    engine.create_game("teaching", 91, game_id)
    asyncio.run(engine.run_game(game_id))
    public = engine.export_replay(game_id, public=True)
    full = engine.export_replay(game_id, public=False)
    path = tmp_path / "replays" / game_id
    write_json(path / "public.json", public)
    write_json(path / "referee.json", full)
    write_json(path / "metrics.json", summarize_usage(full))
    with TestClient(create_app(tmp_path)) as client:
        assert client.get("/v1/games").json()[0]["game_id"] == game_id
        assert client.get(f"/v1/games/{game_id}/replay").json() == public
        assert client.get(f"/v1/games/{game_id}/referee").status_code == 404
        assert client.get(f"/v1/games/{game_id}/metrics").json()["model_calls"] == 0
        assert client.get(f"/v1/games/{game_id}/evaluation").status_code == 404
        write_json(
            path / "public.json", {**public, "failed_attempts": [{"trace": "private"}]}
        )
        assert client.get(f"/v1/games/{game_id}/replay").status_code == 404
        write_json(path / "public.json", full)
        assert client.get(f"/v1/games/{game_id}/replay").status_code == 404
        assert client.get("/v1/games").json() == []


def test_costs_include_cached_tokens_and_failed_attempts():
    """审核重试也会计费，差异化的缓存定价依赖提供方用量。"""
    call = {
        "provider": "deepseek",
        "model": "example",
        "prompt_tokens": 1100,
        "cached_tokens": 100,
        "completion_tokens": 10,
        "latency_ms": 100,
        "success": True,
    }
    replay = {
        "game_id": "sample",
        "actions": [{"kind": "speech", "trace": {"calls": [call]}}],
        "events": [],
        "failed_calls": [dict(call, success=False, latency_ms=300)],
    }
    result = summarize_usage(replay, (1, 2, 4))
    assert result["model_calls"] == 2 and result["failed_requests"] == 1
    assert result["estimated_cost_cny"] == pytest.approx(0.00428)
    assert result["mean_latency_ms"] == 200 and result["p95_latency_ms"] == 300
    replay["failed_calls"][0].update(prompt_tokens=None, cached_tokens=None)
    result = summarize_usage(replay, (1, 2, 4))
    assert result["estimated_cost_cny"] is None and result["calls_missing_usage"] == 1


def test_partial_export_preserves_previous_json(tmp_path):
    """导出中途出现不可序列化的值时，读者依然读到上一份完整结果。"""
    path = tmp_path / "export.json"
    write_json(path, {"day": 1})
    with pytest.raises(ValueError):
        write_json(path, {"day": float("nan")})
    assert json.loads(path.read_text()) == {"day": 1}
    assert list(tmp_path.iterdir()) == [path]
