"""观众开局、阵容验证以及终局身份揭晓的 HTTP 契约。"""

import json
from copy import deepcopy

import pytest
from fastapi.testclient import TestClient

from api import create_app
from src.replays import write_json


@pytest.fixture
def client(tmp_path):
    """API 使用独立数据库与回放目录，测试不会写入项目样本。"""
    with TestClient(create_app(tmp_path, tmp_path / "db")) as session:
        yield session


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
