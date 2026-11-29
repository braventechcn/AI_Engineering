"""用真实的两轮密封投票和主动注入的泄漏检验离线审计。"""

import asyncio
from copy import deepcopy

import pytest

from src.comparison import audit_ballots, audit_deliveries
from src.evaluation import audit_information_boundaries
from src.game import WerewolfGame
from src.players import PlayerAgent


class TaggedPlayer(PlayerAgent):
    """在各席独立私聊和密封提案中植入可识别的标记，并制造首投平票。"""

    async def decide(self, view, kind, legal_targets):
        """保留框架实际构造的提示；在策略输出端赋予测试用目标和私有文字。"""
        decision = await super().decide(view, kind, legal_targets)
        if kind == "night":
            decision.action.text = "狼队暗号-XQ907"
        elif kind == "vote":
            decision.action.target = view.seat % len(view.alive) + 1
            decision.action.reason = f"密封测试-BX{view.seat:02}"
        return decision


@pytest.fixture
def tagged_replays(tmp_path):
    """教学局第一天五席都能投票，循环票使初投、复投分别产生五个公开结果。"""
    engine = WerewolfGame(tmp_path, TaggedPlayer())
    engine.create_game("teaching", 102, game_id="audit")
    asyncio.run(engine.run_game("audit", rounds=1))
    return engine.export_replay("audit", public=False), engine.export_replay(
        "audit", public=True
    )


def test_private_markers_and_separate_ballot_rounds(tagged_replays):
    """狼人私聊标记和别人的密封标记不可见，复投时能看到已宣布的初投。"""
    archive, public = tagged_replays
    markers = {p["seat"]: f"密封测试-BX{p['seat']:02}" for p in archive["players"]}
    voters = [a for a in archive["actions"] if a["kind"] == "vote"]
    assert len(voters) == 10
    assert {a["action"]["reason"] for a in voters} == set(markers.values())
    assert all(
        not any(e["kind"] == "vote" for e in a["view"]["events"]) for a in voters[:5]
    )
    assert all(
        sum(e["kind"] == "vote" for e in a["view"]["events"]) == 5 for a in voters[5:]
    )
    assert audit_information_boundaries(
        archive, public, private_marker="狼队暗号-XQ907"
    )["passed"]
    assert audit_ballots(archive, private_markers=markers)["passed"]
    assert audit_deliveries(archive)["passed"]
    # 在 SDK 纠错的第二次输入中混入其他席位的私有标记，即使首个请求合规也要报告。
    target = voters[1]
    target["trace"]["messages"].append(
        {"role": "user", "content": markers[voters[0]["seat"]]}
    )
    target["trace"]["calls"] = [{"input_message_count": 2}, {"input_message_count": 3}]
    audit = audit_ballots(archive, private_markers=markers)
    assert audit["vote_requests_checked"] == 2 and not audit["passed"]
    assert audit["violations"][0]["record_id"] == target["id"]


def test_current_round_reveal_in_failed_input_is_detected(tagged_replays):
    """重试失败的动作仍须检查，复投题面也不能包含本次复投的新票。"""
    archive, _ = tagged_replays
    revote = deepcopy([a for a in archive["actions"] if a["kind"] == "vote"][-1])
    last_reveal = next(e for e in reversed(archive["events"]) if e["kind"] == "vote")
    revote["trace"]["retrieved_event_ids"].append(last_reveal["id"])
    revote.update(id="F0001", calls=[{"input_message_count": 2}])
    archive["failed_attempts"].append(revote)
    result = audit_ballots(archive)
    assert not result["passed"] and result["violations"][0]["record_id"] == "F0001"


@pytest.mark.parametrize(
    "leak", ["wrong_seat", "ballot_copy", "early_reveal", "missing_receipt"]
)
def test_incorrect_delivery_fails_audit(tagged_replays, leak):
    """视图和公开回放不变时，错投、提前公布或缺少回执均可由传输日志独立发现。"""
    archive, _ = tagged_replays
    receipts = archive["deliveries"]
    wolves_chat = next(r for r in receipts if r["payload"].get("kind") == "wolf_chat")
    last_sealed = next(
        r for r in reversed(receipts) if r["message_type"] == "sealed_ballot"
    )
    initial_public = next(
        r
        for r in receipts
        if r["payload"].get("kind") == "vote" and r["ballot_round"] == 2
    )
    if leak == "wrong_seat":
        villager = next(
            p["seat"] for p in archive["players"] if p["role"] == "villager"
        )
        wolves_chat["recipient"] = f"player:{villager}"
    elif leak == "ballot_copy":
        last_sealed["recipient"] = "player:1"
    elif leak == "early_reveal":
        receipts.remove(initial_public)
        receipts.insert(receipts.index(last_sealed), initial_public)
    else:
        receipts.remove(initial_public)
    for seq, receipt in enumerate(receipts, 1):
        receipt["sequence"] = seq
    assert not audit_deliveries(archive)["passed"]
