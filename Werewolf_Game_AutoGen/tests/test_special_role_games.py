"""标准局神职的夜间调度、私有知识与跨进程恢复验收。"""

import asyncio

import pytest

from src.game import WerewolfGame
from src.players import PlayerAgent
from src.schemas import AgentDecision, PlayerAction


def test_resume_between_private_night_turns(tmp_path):
    """在查验前后分别重启，主持人恢复同一张身份卡和已提交的查验结果。"""
    game_id = "private-skills"

    def engine(directory="interrupted"):
        return WerewolfGame(tmp_path / directory, PlayerAgent())

    game = engine()
    opening = game.create_game(
        "standard", 102, game_id=game_id, special_roles=("seer", "witch")
    )
    roles = {p["role"]: p["seat"] for p in opening["players"]}
    first = asyncio.run(game.run_game(game_id, max_steps=2))
    assert first["phase"] == "seer" and first["day"] == 1
    assert game.export_replay(game_id, public=True)["phase"] == "night"

    recovered = engine()
    second = asyncio.run(recovered.run_game(game_id, max_steps=1))
    assert second["phase"] == "witch"
    assert second["actions"][-1]["seat"] == roles["seer"]
    assert recovered.export_replay(game_id, public=True)["phase"] == "night"
    resumed = engine()
    final = asyncio.run(resumed.run_game(game_id))
    reference = engine("continuous")
    reference.create_game(
        "standard", 102, game_id=game_id, special_roles=("seer", "witch")
    )
    assert final == asyncio.run(reference.run_game(game_id))
    assert final["winner"] in ("wolves", "villagers")

    actions = final["actions"]
    assert [a["kind"] for a in actions[:4]] == ["night", "night", "seer", "witch"]
    assert (
        actions[2]["view"]["role"] == "seer" and actions[3]["view"]["role"] == "witch"
    )
    permissions = {
        "seer_result": "seer",
        "witch_status": "witch",
        "witch_action": "witch",
    }
    skills = [e for e in final["events"] if e["kind"] in permissions]
    assert {event["kind"] for event in skills} == set(permissions)
    for event in skills:
        assert event["audience"] == [roles[permissions[event["kind"]]]]
    for action in actions:
        view = action["view"]
        for event in view["events"]:
            if event["kind"] in permissions:
                assert permissions[event["kind"]] == view["role"]
            if event["kind"] == "wolf_chat":
                assert view["role"] == "wolf"
    public = resumed.export_replay(game_id, public=True)
    assert all(e["audience"] is None for e in public["events"])
    assert all("role" not in p for p in public["players"])
    assert {e["kind"] for e in public["events"]}.isdisjoint(permissions)

    for receipt in final["deliveries"]:
        event = receipt["payload"]
        if receipt["message_type"] == "observation" and event["kind"] in permissions:
            assert receipt["recipient"] == f"player:{roles[permissions[event['kind']]]}"


@pytest.mark.parametrize("fire", [False, True])
def test_exiled_hunter_acts_before_wolf_parity_and_can_resume(tmp_path, fire):
    """日二处决猎人后达到狼民平衡，其离场选择仍可改变胜负。"""

    class ScenarioPlayer(PlayerAgent):
        async def decide(self, view, kind, legal_targets):
            if kind == "night":
                action = PlayerAction(
                    text="确认本夜目标。", target=villagers[0 if view.day == 1 else 2]
                )
            elif kind == "speech":
                action = PlayerAction(text="请大家说明投票依据。")
            elif kind == "vote":
                target = villagers[1] if view.day == 1 else hunter
                action = PlayerAction(
                    target=target if target in legal_targets else legal_targets[0]
                )
            elif kind == "hunter":
                assert view.seat == hunter and hunter not in view.alive
                assert any(
                    e.kind == "exile" and e.target == hunter for e in view.events
                )
                action = PlayerAction(target=wolf if fire else None)
            else:
                raise AssertionError(kind)
            return AgentDecision(action=action)

    # 预先约定的行动序列用于覆盖胜负边界，每次实际出局、发言和投票均经主持人。
    game = WerewolfGame(tmp_path, ScenarioPlayer())
    game_id = "hunter-departure"
    opening = game.create_game(
        "standard", 102, game_id=game_id, special_roles=("hunter",)
    )
    wolf = next(p["seat"] for p in opening["players"] if p["role"] == "wolf")
    hunter = next(p["seat"] for p in opening["players"] if p["role"] == "hunter")
    villagers = [p["seat"] for p in opening["players"] if p["role"] == "villager"]
    state = asyncio.run(game.run_game(game_id, max_steps=32))
    assert (state["day"], state["phase"], state["winner"]) == (2, "hunter", None)
    assert len(state["alive"]) == 4 and hunter not in state["alive"]
    assert game.export_replay(game_id, public=True)["phase"] == "tally"
    recovered = WerewolfGame(tmp_path, ScenarioPlayer())
    result = asyncio.run(recovered.run_game(game_id, max_steps=1))
    assert result["actions"][-1]["kind"] == "hunter"
    shots = [e for e in result["events"] if e["kind"] == "hunter_shot"]
    if fire:
        assert (result["day"], result["phase"], result["winner"]) == (3, "night", None)
        assert wolf not in result["alive"]
        assert [(e["actor"], e["target"], e["audience"]) for e in shots] == [
            (hunter, wolf, None)
        ]
    else:
        assert result["winner"] == "wolves" and not shots
