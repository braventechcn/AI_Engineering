"""观众开局、阵容验证以及终局身份揭晓的 HTTP 契约。"""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from datetime import datetime
from threading import Barrier

import pytest
from fastapi.testclient import TestClient

from api import create_app
from src.replays import write_json


@pytest.fixture
def client(tmp_path):
    """API 使用独立数据库与回放目录，测试不会写入项目样本。"""
    with TestClient(create_app(tmp_path, tmp_path / "db")) as session:
        yield session


def finish_game(client, game_id: str) -> dict:
    """像同一浏览器反复点击推进，直到主持人宣布胜负。"""
    base = f"/v1/games/{game_id}"
    state = client.get(base + "/state").json()
    for _ in range(100):
        if state["phase"] == "finished":
            return state
        response = client.post(base + "/advance", json={"cursor": state["cursor"]})
        assert response.status_code == 200, response.text
        current = response.json()
        assert current["events"][: len(state["events"])] == state["events"]
        assert current["cursor"] == current["events"][-1]["id"] != state["cursor"]
        state = current
    pytest.fail("现场牌局没有在预期步数内到达终局")


@pytest.mark.parametrize(
    "roles",
    [
        [],
        ["seer"],
        ["witch"],
        ["hunter"],
        ["seer", "witch"],
        ["seer", "hunter"],
        ["witch", "hunter"],
        ["seer", "witch", "hunter"],
    ],
)
def test_new_local_game_can_reveal_only_final_seat_roles(client, roles):
    """每个特殊身份可独立加入，组合牌局也会完整运行并只公开座位和身份。"""
    result = client.post(
        "/v1/games", json={"mode": "standard", "roles": roles, "seed": 102}
    )
    assert result.status_code == 201 and set(result.json()) == {"game_id"}
    game_id = result.json()["game_id"]
    base = f"/v1/games/{game_id}"
    opened = client.get(base + "/state").json()
    assert (
        opened["day"] == 1 and opened["phase"] == "night" and opened["winner"] is None
    )
    assert [e["kind"] for e in opened["events"]] == ["game_opened"]
    assert client.get(base + "/roles").status_code == 409
    assert client.get(base + "/replay").status_code == 404
    summary = client.get("/v1/games/live").json()[0]
    assert summary["game_id"] == game_id and set(summary["special_roles"]) == set(roles)
    assert datetime.fromisoformat(summary["created_at"]).utcoffset() is not None
    finish_game(client, game_id)
    assert client.get("/v1/games/live").json() == []
    archive = client.get("/v1/games").json()[0]
    assert archive["created_at"] == summary["created_at"] and archive["saved_at"]
    assert archive["player_model"] == "scripted"
    assert set(archive["special_roles"]) == set(roles)
    public = client.get(base + "/replay").json()
    assert public["phase"] == "finished" and public["events"][-1]["kind"] == "game_over"
    assert public["winner"] and all(e["audience"] is None for e in public["events"])
    assert all(set(p) == {"personality", "seat"} for p in public["players"])
    assert client.get(base + "/metrics").json()["model_calls"] == 0
    assert client.get(base + "/referee").status_code == 404
    reveal = client.get(base + "/roles")
    assert reveal.status_code == 200 and set(reveal.json()) == {"players"}
    players = reveal.json()["players"]
    assert len(players) == 8 and all(set(p) == {"seat", "role"} for p in players)
    assert {p["role"] for p in players} == {"wolf", "villager", *roles}


@pytest.mark.parametrize(
    "payload",
    [
        {"mode": "teaching", "roles": ["seer"]},
        {"mode": "standard", "roles": ["witch", "witch"]},
        {"mode": "standard", "roles": ["invalid"]},
        {"mode": "standard", "roles": [], "provider": "remote"},
    ],
)
def test_invalid_setup_returns_422(client, payload):
    """错误身份、重复角色及未支持的设置不能创建对局。"""
    assert client.post("/v1/games", json=payload).status_code == 422
    assert client.get("/v1/games").json() == []


def test_role_reveal_requires_public_end_and_matching_referee(client, tmp_path):
    """即使裁判文件存在，玩家也不能提前获取身份；错局或附加私有字段不会透出。"""
    game_id = client.post("/v1/games", json={}).json()["game_id"]
    route = f"/v1/games/{game_id}/roles"
    finish_game(client, game_id)
    archive = tmp_path / "replays" / game_id
    public = json.loads((archive / "public.json").read_text())
    referee = json.loads((archive / "referee.json").read_text())
    write_json(archive / "public.json", {**public, "phase": "speech"})
    assert client.get(route).status_code == 409
    missing_end = [e for e in public["events"] if e["kind"] != "game_over"]
    write_json(archive / "public.json", {**public, "events": missing_end})
    assert client.get(route).status_code == 409
    write_json(archive / "public.json", public)
    write_json(archive / "referee.json", {**referee, "game_id": "different"})
    assert client.get(route).status_code == 404
    referee["players"][0]["role"] = "裁判专用角色标记"
    write_json(archive / "referee.json", referee)
    assert client.get(route).status_code == 404
    assert "裁判专用角色标记" not in client.get(route).text


def test_dawn_accepts_only_public_seat_numbers(client, tmp_path):
    """原格式与新版多席出局均可读；其他事件、非席位值及私有扩展会被拒绝。"""
    game_id = client.post("/v1/games", json={}).json()["game_id"]
    route = f"/v1/games/{game_id}/replay"
    finish_game(client, game_id)
    public = client.get(route).json()
    path = tmp_path / "replays" / game_id / "public.json"
    for kind, value, status in [
        ("dawn", [1, 2], 200),
        ("speech", [1, 2], 404),
        ("dawn", [False, 2], 404),
        ("dawn", [3, 3], 404),
        ("dawn", [99], 404),
    ]:
        record = deepcopy(public)
        next(e for e in record["events"] if e["kind"] == kind)["eliminated_seats"] = (
            value
        )
        write_json(path, record)
        assert client.get(route).status_code == status


def test_live_game_resumes_without_advancing_and_seals_votes(client, tmp_path):
    """开局保持零行动，刷新或进程重启后停在原处，投票在同一界面更新里揭晓。"""
    game_id = client.post("/v1/games", json={"mode": "teaching", "seed": 71}).json()[
        "game_id"
    ]
    base = f"/v1/games/{game_id}"
    opening = client.get(base + "/state").json()
    assert client.get(base + "/state").json() == opening
    assert not (tmp_path / "replays" / game_id).exists()
    with TestClient(create_app(tmp_path, tmp_path / "db")) as restored:
        assert restored.get(base + "/state").json() == opening
        state = restored.post(
            base + "/advance", json={"cursor": opening["cursor"]}
        ).json()
        assert [e["kind"] for e in state["events"]] == ["game_opened", "dawn"]
        assert state["phase"] == "speech" and len(state["alive"]) == 5
        assert (
            client.post(base + "/advance", json={"cursor": opening["cursor"]}).json()
            == state
        )
        for _ in range(5):
            prior = state
            state = client.post(
                base + "/advance", json={"cursor": state["cursor"]}
            ).json()
            assert [e["kind"] for e in state["events"][len(prior["events"]) :]] == [
                "speech"
            ]
        assert state["phase"] == "vote"
        assert not any(e["kind"] == "vote" for e in state["events"])
        revealed = restored.post(
            base + "/advance", json={"cursor": state["cursor"]}
        ).json()
        assert sum(e["kind"] == "vote" for e in revealed["events"]) == 5
        assert all(e["audience"] is None for e in revealed["events"])
        assert not any(
            k in revealed
            for k in ("pending", "seed", "settings", "deliveries", "actions")
        )
        assert all(set(p) == {"seat", "personality"} for p in revealed["players"])


def test_two_browsers_cannot_advance_the_same_event_twice(client, tmp_path):
    """独立 API 实例并发提交同一光标，至多发布一次天亮公告。"""
    game_id = client.post("/v1/games", json={"seed": 10}).json()["game_id"]
    base = f"/v1/games/{game_id}"
    opening = client.get(base + "/state").json()
    barrier = Barrier(2)

    def advance(session):
        barrier.wait(timeout=5)
        return session.post(
            base + "/advance", json={"cursor": opening["cursor"]}
        ).status_code

    with TestClient(create_app(tmp_path, tmp_path / "db")) as second:
        with ThreadPoolExecutor(max_workers=2) as workers:
            statuses = list(workers.map(advance, (client, second)))
    assert 200 in statuses and set(statuses) <= {200, 409}
    latest = client.get(base + "/state").json()
    assert [event["kind"] for event in latest["events"]] == ["game_opened", "dawn"]
    assert (
        client.post(base + "/advance", json={"cursor": opening["cursor"]}).json()
        == latest
    )


def test_legacy_archives_use_public_lineup_and_saved_time(client, tmp_path):
    """没有建局时间的旧档保留空值，按公开存档时间排列并且不依赖裁判身份。"""
    paths = []
    for roles in ([], ["hunter", "witch"]):
        game_id = client.post(
            "/v1/games", json={"mode": "standard", "roles": roles, "seed": 2}
        ).json()["game_id"]
        finish_game(client, game_id)
        archive = tmp_path / "replays" / game_id
        (archive / "metrics.json").unlink()
        (archive / "referee.json").unlink()
        paths.append(archive)
    for index, archive in enumerate(paths):
        stamp = 1_700_000_000 + index
        os.utime(archive / "public.json", (stamp, stamp))
    games = client.get("/v1/games").json()
    assert [g["game_id"] for g in games] == [paths[1].name, paths[0].name]
    assert games[0]["special_roles"] == ["witch", "hunter"]
    assert games[1]["special_roles"] == []
    assert all(g["created_at"] is None and g["player_model"] is None for g in games)
    assert all(
        set(g)
        == {
            "game_id",
            "day",
            "mode",
            "winner",
            "special_roles",
            "created_at",
            "saved_at",
            "player_model",
            "provider",
        }
        for g in games
    )
    assert datetime.fromisoformat(games[0]["saved_at"]).timestamp() == 1_700_000_001


def test_rag_setting_is_per_game_across_resume_and_changes_actual_retrieval(
    client, tmp_path
):
    """交错推进两局并重启服务，各行动实际使用其建局时的记忆策略。"""
    games = {}
    for enabled in (False, True):
        game = client.post(
            "/v1/games", json={"mode": "standard", "seed": 2, "rag_enabled": enabled}
        ).json()["game_id"]
        base = f"/v1/games/{game}"
        opened = client.get(base + "/state").json()
        assert opened["rag_enabled"] is enabled
        assert client.post(base + "/evaluation").status_code == 409
        assert (
            client.post(base + "/advance", json={"cursor": opened["cursor"]}).json()[
                "rag_enabled"
            ]
            is enabled
        )
        games[enabled] = game
    with TestClient(create_app(tmp_path, tmp_path / "db")) as reopened:
        for enabled, game in games.items():
            assert (
                reopened.get(f"/v1/games/{game}/state").json()["rag_enabled"] is enabled
            )
            assert finish_game(reopened, game)["rag_enabled"] is enabled
            folder = tmp_path / "replays" / game
            replay = json.loads((folder / "referee.json").read_text())
            traces = [action["trace"] for action in replay["actions"]]
            assert all(trace["rag_enabled"] is enabled for trace in traces)
            assert any(trace["retrieved_event_ids"] for trace in traces) is enabled
            assert "rag_enabled" not in json.loads((folder / "public.json").read_text())


def test_rag_evaluation_uses_own_day_two_and_prefer_existing_model_report(
    client, tmp_path
):
    """两局独立冻结和评分，公开证据均可回到同局；重复生成复用缓存，兼容先前模型样例。"""
    game_ids = []
    for _ in range(2):
        game = client.post("/v1/games", json={"mode": "standard", "seed": 2}).json()[
            "game_id"
        ]
        game_ids.append(game)
        base = f"/v1/games/{game}"
        state = finish_game(client, game)
        assert client.get(base + "/evaluation").status_code == 404
        response = client.post(base + "/evaluation")
        assert response.status_code == 200, response.text
        report = response.json()
        assert (
            report["day"] == 2
            and report["provider"] == "local"
            and report["model"] == "scripted"
        )
        assert report["memory_budget"] == 420
        public_ids = {e["id"] for e in state["events"]}
        for arm in report["arms"].values():
            assert set(arm["included_public_ids"]) <= public_ids
            assert set(arm["retrieved_public_ids"]) <= set(arm["included_public_ids"])
            assert set(arm["citations"]) <= public_ids
            assert "trace" not in arm and arm["memory_chars"] <= 420
        assert not report["arms"]["recent_only"]["retrieved_public_ids"]
        assert report["arms"]["rag"]["retrieved_public_ids"]
        assert set(report) == {
            "day",
            "seat",
            "question",
            "model",
            "provider",
            "memory_budget",
            "evidence",
            "arms",
        }
        path = tmp_path / "evaluation" / game / "rag_comparison.json"
        modified = path.stat().st_mtime_ns
        assert client.get(base + "/evaluation").json() == report
        assert client.post(base + "/evaluation").json() == report
        assert modified == path.stat().st_mtime_ns

    original = game_ids[0]
    directory = tmp_path / "evaluation"
    scene = json.loads((directory / original / "day2_scene.json").read_text())
    cached = json.loads((directory / original / "rag_comparison.json").read_text())
    # 模拟旧布局的模型报告，用于验证选择同一局的来源及报告优先级。
    write_json(directory / "day2_scene.json", scene)
    write_json(
        directory / "rag_comparison.json",
        {**cached, "model": "sample-recorded-model", "provider": "glm"},
    )
    for verb in (client.get, client.post):
        assert verb(f"/v1/games/{original}/evaluation").json()["provider"] == "glm"
        assert verb(f"/v1/games/{game_ids[1]}/evaluation").json()["provider"] == "local"


def test_rag_evaluation_requires_eligible_archived_view(client, tmp_path):
    """仅有首日行动时应说明缺少标注材料，不会替换成教学样例。"""
    game = client.post("/v1/games", json={"mode": "standard", "seed": 2}).json()[
        "game_id"
    ]
    finish_game(client, game)
    archive = tmp_path / "replays" / game / "referee.json"
    referee = json.loads(archive.read_text())
    referee["actions"] = [a for a in referee["actions"] if a["day"] == 1]
    write_json(archive, referee)
    response = client.post(f"/v1/games/{game}/evaluation")
    assert response.status_code == 422 and "第二天" in response.json()["detail"]
    assert not (tmp_path / "evaluation" / game / "rag_comparison.json").exists()
