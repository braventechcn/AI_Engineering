"""终局公开发言证据的来源、封闭边界与旧档兼容性。"""

import asyncio
import json
from copy import deepcopy

import pytest

from src.evidence import read_game_evidence
from src.game import WerewolfGame
from src.players import PlayerAgent
from src.replays import write_json


@pytest.fixture(scope="module")
def table(tmp_path_factory):
    """打完包含夜间私聊、神职、公开发言和揭票的真实规则局。"""
    engine = WerewolfGame(tmp_path_factory.mktemp("tables"), PlayerAgent())
    game_id = "trace-table"
    engine.create_game(
        "standard", 2, game_id, special_roles=("seer", "witch", "hunter")
    )
    asyncio.run(engine.run_game(game_id))
    return engine.export_replay(game_id, public=True), engine.export_replay(
        game_id, public=False
    )


def report(tmp_path, public, referee):
    """将裁判档与公开回放按实际目录约定交给读取器。"""
    write_json(tmp_path / "replays" / public["game_id"] / "referee.json", referee)
    return read_game_evidence(tmp_path, public)


def test_public_report_preserves_separate_retrieval_input_and_citations(
    tmp_path, table
):
    """一局中的每次发言、每张已揭选票都只展示决策之前的公开发言证据。"""
    public, referee = table
    data = report(tmp_path, public, referee)
    records = {a["id"]: a for a in referee["actions"]}
    spoken = {}
    for row in data["actions"]:
        move = records[row["action_id"]]
        assert row["kind"] == move["kind"] and row["seat"] == move["seat"]
        assert (row["input_source"], row["provider"], row["model"]) == (
            "local_context",
            "local",
            "scripted",
        )
        assert row["retrieved_ids"] == [
            i for i in move["trace"]["retrieved_event_ids"] if i in spoken
        ]
        assert row["included_ids"] == [
            i for i in move["trace"]["included_event_ids"] if i in spoken
        ]
        assert row["cited_ids"] == [
            i for i in move["action"]["evidence_ids"] if i in spoken
        ]
        assert set(row["cited_ids"]) <= set(row["included_ids"])
        if row["kind"] == "speech":
            spoken[row["event_id"]] = row["text"]
    assert {e: s["text"] for e, s in data["speeches"].items()} == spoken
    assert [r["event_id"] for r in data["actions"]] == [
        e["id"] for e in public["events"] if e["kind"] in ("speech", "vote")
    ]
    assert all(
        e["text"] not in json.dumps(data, ensure_ascii=False)
        for e in referee["events"]
        if e["kind"] == "wolf_chat"
    )


def test_remote_input_uses_successful_request_and_rejects_unconfirmed_history(
    tmp_path, table
):
    """只有与成功请求正文一致的选段才标示为模型输入，失败尝试不产生新的公开动作。"""
    public, original = table
    referee = deepcopy(original)
    record = next(
        a for a in referee["actions"] if a["kind"] == "speech" and a["day"] == 2
    )
    trace = record["trace"]
    trace["calls"] = [
        {
            "success": False,
            "provider": "glm",
            "model": "glm-test",
            "input_message_count": 2,
        },
        {
            "success": True,
            "provider": "glm",
            "model": "glm-test",
            "input_message_count": 3,
        },
    ]
    trace["messages"].append(
        {"role": "user", "content": "私有重试指令，仅供模型修复输出"}
    )
    trace["retrieved_event_ids"].extend(["H9999", "E9999"])
    data = report(tmp_path, public, referee)
    row = next(a for a in data["actions"] if a["action_id"] == record["id"])
    assert (row["input_source"], row["model"]) == ("model_request", "glm-test")
    assert row["included_ids"] and row["retrieved_ids"] and row["cited_ids"]
    assert "私有重试指令" not in json.dumps(data, ensure_ascii=False)
    assert "E9999" not in row["retrieved_ids"] and "H9999" not in row["retrieved_ids"]
    payload = json.loads(trace["messages"][1]["content"])
    payload["history"] = ""
    trace["messages"][1]["content"] = json.dumps(payload)
    row = next(
        a
        for a in report(tmp_path, public, referee)["actions"]
        if a["action_id"] == record["id"]
    )
    assert row["input_source"] is None and row["included_ids"] is None
    assert row["retrieved_ids"] and row["cited_ids"]


def test_missing_record_distinguished_from_no_retrieval(tmp_path, table):
    """旧回放能显示已公开内容，但缺失的选段与请求不能当作空集合或脚本决策。"""
    public, original = table
    referee = deepcopy(original)
    first, second = [a for a in referee["actions"] if a["kind"] == "speech"][:2]
    first["trace"].update(rag_enabled=False, retrieved_event_ids=[])
    second.pop("trace")
    first_row, second_row = report(tmp_path, public, referee)["actions"][:2]
    assert first_row["rag_enabled"] is False and first_row["retrieved_ids"] == []
    assert second_row["rag_enabled"] is None and second_row["retrieved_ids"] is None
    assert second_row["input_source"] is None and second_row["included_ids"] is None
    assert second_row["cited_ids"] == [
        i for i in second["action"]["evidence_ids"] if i == first_row["event_id"]
    ]


def test_rejects_wrong_table_and_unfinished_game(tmp_path, table):
    """终局以及公开事件必须属于同一局，不允许使用错配的裁判记录。"""
    public, referee = table
    with pytest.raises(ValueError):
        report(tmp_path, {**public, "phase": "night"}, referee)
    with pytest.raises(ValueError):
        report(tmp_path, public, {**referee, "game_id": "another-table"})


def test_http_evidence_is_read_only_and_only_opens_after_public_game_over(
    tmp_path, table
):
    """现场开局拒绝读取证据，完整归档允许读取同一盘已公布的动作。"""
    from fastapi.testclient import TestClient

    from api import create_app

    public, referee = table
    archive = tmp_path / "replays" / public["game_id"]
    write_json(archive / "public.json", public)
    write_json(archive / "referee.json", referee)
    with TestClient(create_app(data_dir=tmp_path)) as client:
        game_id = client.post("/v1/games", json={"mode": "teaching"}).json()["game_id"]
        assert client.get(f"/v1/games/{game_id}/evidence").status_code == 409
        response = client.get(f"/v1/games/{public['game_id']}/evidence")
        assert response.status_code == 200
        assert response.json() == read_game_evidence(tmp_path, public)
        write_json(archive / "referee.json", {**referee, "game_id": "another-table"})
        assert client.get(f"/v1/games/{public['game_id']}/evidence").status_code == 404
