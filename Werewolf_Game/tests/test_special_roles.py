"""验证八人可选神职的夜间顺序、权限、行动契约与同时结算。"""

import asyncio
import json
from copy import deepcopy
from itertools import combinations

import pytest
from test_players import fake_client

from src.moderator import Moderator
from src.players import PlayerAgent
from src.schemas import AgentDecision, PlayerAction


def create(roles=("seer", "witch", "hunter")):
    """固定发牌后提供裁判局面和按身份检索的座位。"""
    board = Moderator.create_game("standard", 102, "roles-test", special_roles=roles)
    seats = {p["role"]: p["seat"] for p in board["players"]}
    return board, seats


def act(board, **fields):
    """向真实规则入口提交当前座位的动作。"""
    kind = board["phase"]
    seat, targets = Moderator.next_player(board, kind)
    view = Moderator.player_view(board, seat)
    decision = AgentDecision(action=PlayerAction(**fields))
    Moderator.accept_action(board, view, kind, targets, decision)


def attack(board, target):
    """让本夜所有仍存活的狼选择同一目标。"""
    while board["phase"] == "night":
        act(board, target=target, text="同意此夜间目标。")


def test_optional_roles_replace_good_seats_and_keep_original_deal():
    """八种牌组保留相同的狼队、座位与性格，未启用时没有技能状态。"""
    base, _ = create(())
    available = ("seer", "witch", "hunter")
    for count in range(4):
        for roles in combinations(available, count):
            board, seats = create(roles)
            assert board == create(tuple(reversed(roles)))[0]
            assert {
                (p["seat"], p["personality"], p["role"] == "wolf")
                for p in board["players"]
            } == {
                (p["seat"], p["personality"], p["role"] == "wolf")
                for p in base["players"]
            }
            assert set(seats) == {"wolf", "villager", *roles}
            assert sum(p["role"] == "villager" for p in board["players"]) == 6 - count
    assert "witch_potions" not in base and "special_roles" not in base
    with pytest.raises(ValueError):
        Moderator.create_game("teaching", 102, "roles-test", special_roles=["hunter"])
    for invalid in [("seer", "seer"), ("guard",)]:
        with pytest.raises(ValueError):
            create(invalid)


def test_seer_alignment_and_witch_inventory_are_seat_private():
    """查验神职只返回好人；使用解药后下夜不再提供刀口，毒与刀重合只出局一次。"""
    board, seats = create()
    attack(board, seats["seer"])
    assert board["phase"] == "seer"
    with pytest.raises(ValueError):
        act(board, target=seats["seer"])
    act(board, target=seats["hunter"])
    assert board["phase"] == "witch"
    seer = Moderator.player_view(board, seats["seer"])
    result = [e for e in seer.events if e.kind == "seer_result"][-1]
    assert result.text.endswith("是好人。") and result.audience == [seats["seer"]]
    witch = Moderator.player_view(board, seats["witch"])
    assert witch.witch_options()["heal"] == [seats["seer"]]
    assert {"heal", "poison", "pass"} == set(witch.witch_options())
    for player in board["players"]:
        kinds = {e.kind for e in Moderator.player_view(board, player["seat"]).events}
        assert ("seer_result" in kinds) == (player["role"] == "seer")
        assert ("witch_status" in kinds) == (player["role"] == "witch")
        assert ("wolf_chat" in kinds) == (player["role"] == "wolf")
    act(board, potion="heal", target=seats["seer"])
    Moderator.announce_dawn(board)
    assert len(board["alive"]) == 8 and set(board["witch_potions"]) == {"poison"}

    board.update(day=2, phase="night", pending={})
    attack(board, seats["hunter"])
    act(board, target=seats["wolf"])
    assert (
        Moderator.player_view(board, seats["seer"]).events[-1].text.endswith("是狼人。")
    )
    private = Moderator.player_view(board, seats["witch"])
    status = next(e for e in reversed(private.events) if e.kind == "witch_status")
    assert status.target is None and set(private.witch_options()) == {"poison", "pass"}
    before = deepcopy(board)
    for invalid in [
        {"potion": "heal", "target": seats["hunter"]},
        {"potion": "pass", "target": seats["wolf"]},
    ]:
        with pytest.raises(ValueError):
            act(board, **invalid)
        assert board == before
    act(board, potion="poison", target=seats["hunter"])
    Moderator.announce_dawn(board)
    assert board["phase"] == "speech" and board["winner"] is None
    assert (
        board["events"][-1]["kind"] == "dawn"
        and board["events"][-1]["target"] == seats["hunter"]
    )
    assert board["witch_potions"] == []


def test_witch_cannot_save_self_but_can_act_before_simultaneous_deaths():
    """被刀女巫仍可毒人，两人同时出局且公告隐藏死因；被毒猎人不开枪。"""
    board, seats = create(("witch", "hunter"))
    attack(board, seats["witch"])
    witch = Moderator.player_view(board, seats["witch"])
    assert witch.events[-1].target == seats["witch"]
    assert "heal" not in witch.witch_options()
    with pytest.raises(ValueError):
        act(board, potion="heal", target=seats["witch"])
    act(board, potion="poison", target=seats["hunter"])
    assert seats["witch"] in board["alive"] and seats["hunter"] in board["alive"]
    Moderator.announce_dawn(board)
    dawn = board["events"][-1]
    assert dawn["eliminated_seats"] == sorted([seats["witch"], seats["hunter"]])
    assert (
        dawn["target"] is None and "毒" not in dawn["text"] and "狼" not in dawn["text"]
    )
    assert board["phase"] == "speech" and len(board["alive"]) == 6


@pytest.mark.parametrize("source", ["dawn", "tally"])
@pytest.mark.parametrize("fire", [True, False])
def test_last_hunter_finishes_before_victory(source, fire):
    """一狼、一猎、一民残局。猎人出局后本已平衡，射中末狼能逆转，弃枪则狼胜。"""
    board, seats = create(("hunter",))
    wolf, hunter, villager = seats["wolf"], seats["hunter"], seats["villager"]
    board["alive"] = [wolf, hunter, villager]
    if source == "dawn":
        attack(board, hunter)
        Moderator.announce_dawn(board)
    else:
        board.update(
            phase="tally",
            pending={str(wolf): hunter, str(hunter): wolf, str(villager): hunter},
        )
        Moderator.resolve_votes(board)
    assert board["phase"] == "hunter" and board["winner"] is None
    assert Moderator.next_player(board, "hunter") == (hunter, [wolf, villager])
    with pytest.raises(ValueError):
        act(board, target=hunter)
    act(board, target=wolf if fire else None)
    assert board["winner"] == ("villagers" if fire else "wolves")
    shots = [e for e in board["events"] if e["kind"] == "hunter_shot"]
    assert [(e["actor"], e["target"]) for e in shots] == (
        [(hunter, wolf)] if fire else []
    )


def test_special_model_contract_retries_invalid_potion_and_accepts_abstention():
    """捕获 SDK 的真实出站 JSON；药物-目标校验失败时向同一席纠错。"""

    async def run():
        board, seats = create()
        attack(board, seats["witch"])
        responses = [
            {"target": seats["hunter"]},
            {"text": "决定用解药。", "target": seats["witch"]},
            {"potion": "heal", "target": seats["witch"]},
            {"potion": "pass", "target": None},
            {"target": None},
        ]
        requests = []
        client = fake_client(responses, requests)
        agent = PlayerAgent(client)
        try:
            for kind in ("seer", "witch"):
                seat, targets = Moderator.next_player(board, kind)
                view = Moderator.player_view(board, seat)
                decision = await agent.decide(view, kind, targets)
                Moderator.accept_action(board, view, kind, targets, decision)
            payloads = [json.loads(req["messages"][1]["content"]) for req in requests]
            assert len(payloads) == 4 and "potion_options" not in payloads[0]
            assert set(payloads[1]["potion_options"]) == {"poison", "pass"}
            assert {
                example["potion"] for example in payloads[1]["response_examples"]
            } == {"poison", "pass"}
            assert (
                '"potion":"pass","target":null' in requests[1]["messages"][0]["content"]
            )
            assert "狼队选择了" in payloads[1]["history"]
            assert "查验结果" not in payloads[1]["history"]
            assert "请重新" in requests[2]["messages"][-1]["content"]
            assert "potion" in requests[3]["messages"][-1]["content"]

            Moderator.announce_dawn(board)
            board.update(phase="night", pending={}, day=2)
            attack(board, seats["hunter"])
            act(board, target=seats["wolf"])
            assert board["phase"] == "dawn"  # 女巫已死，自动跳过用药阶段。
            Moderator.announce_dawn(board)
            seat, targets = Moderator.next_player(board, "hunter")
            decision = await agent.decide(
                Moderator.player_view(board, seat), "hunter", targets
            )
            assert decision.action.target is None
        finally:
            await client.aclose()

    asyncio.run(run())
