"""通过真实 AutoGen 运行时核对逐席投递、密封投票、故障恢复和结算。"""

import asyncio
import json

import pytest

from src.game import GameBusyError, WerewolfGame
from src.players import PlayerAgent
from src.schemas import AgentDecision, PlayerAction

NIGHT_CANARY = "狼队私聊独有的口令 W3141"


class CyclicVoter(PlayerAgent):
    """在教学局按座位循环投票，两次计票均产生平票。"""

    async def decide(self, view, kind, legal_targets):
        """提供带私有标记的夜聊及可预先核对的票型。"""
        if kind == "night":
            action = PlayerAction(text=NIGHT_CANARY, target=legal_targets[0])
        elif kind == "vote":
            action = PlayerAction(
                target=view.seat % 5 + 1, reason=f"我的密封票-{view.seat}"
            )
        else:
            action = PlayerAction(text=f"{view.seat} 号希望比较本轮发言。")
        return AgentDecision(action=action)


def test_private_delivery_and_revote_order(tmp_path):
    """两个独立轮次都必须等最后一票交到主持人后才向玩家公开。"""
    engine = WerewolfGame(tmp_path, CyclicVoter())
    engine.create_game("teaching", 65, game_id="tie")
    game = asyncio.run(engine.run_game("tie", rounds=1))
    assert (game["day"], game["phase"], len(game["alive"])) == (2, "night", 5)
    receipts = game["deliveries"]
    assert [r["sequence"] for r in receipts] == list(range(1, len(receipts) + 1))
    wolves = {f"player:{p['seat']}" for p in game["players"] if p["role"] == "wolf"}
    player_receipts = [r for r in receipts if r["recipient"] != "moderator"]
    night = [r for r in player_receipts if r["payload"].get("kind") == "wolf_chat"]
    assert len(night) == 4
    assert {r["recipient"] for r in night} == wolves
    for r in player_receipts:
        if r["recipient"] not in wolves:
            assert NIGHT_CANARY not in json.dumps(r, ensure_ascii=False)

    inboxes = {f"player:{i}": [] for i in game["alive"]}
    for r in player_receipts:
        inbox = inboxes[r["recipient"]]
        if r["message_type"] == "observation":
            assert r["sender"] == "moderator"
            inbox.append(r["event_id"])
            event = r["payload"]
            if event["kind"] == "note":
                assert r["recipient"] == f"player:{event['actor']}"
        elif r["message_type"] == "request_action":
            assert r["payload"]["inbox_event_ids"] == inbox
        else:
            pytest.fail(f"座位收到了未声明的消息 {r['message_type']}")

    previous_votes = set()
    for ballot_round in (1, 2):
        group = [r for r in receipts if r["ballot_round"] == ballot_round]
        ballots = [r for r in group if r["message_type"] == "sealed_ballot"]
        assert len(ballots) == 5
        assert all(r["recipient"] == "moderator" for r in ballots)
        releases = [r for r in group if r["payload"].get("kind") == "vote"]
        assert max(r["sequence"] for r in ballots) < min(
            r["sequence"] for r in releases
        )
        assert len(releases) == 25  # 五张票各送达五个独立收件箱。
        current_votes = {r["event_id"] for r in releases}
        for r in group:
            if r["message_type"] == "request_action":
                visible = set(r["payload"]["inbox_event_ids"])
                assert visible.isdisjoint(current_votes)
                assert previous_votes.issubset(visible)
        previous_votes.update(current_votes)
    public = engine.export_replay("tie", public=True)
    assert "deliveries" not in public and NIGHT_CANARY not in json.dumps(
        public, ensure_ascii=False
    )


def test_mid_vote_restart_restores_each_inbox_without_redelivery(tmp_path):
    """第一个投票人交票后冷启动，同连续运行的事件、行动和真实收据完全一致。"""
    original = WerewolfGame(tmp_path / "partial", PlayerAgent())
    original.create_game("standard", 102, game_id="resume")
    partial = asyncio.run(original.run_game("resume", max_steps=11))
    assert partial["phase"] == "vote" and len(partial["pending"]) == 1
    assert not any(e["kind"] == "vote" for e in partial["events"])
    assert sum(r["message_type"] == "sealed_ballot" for r in partial["deliveries"]) == 1

    recovered = WerewolfGame(tmp_path / "partial", PlayerAgent())
    actual = asyncio.run(recovered.run_game("resume"))
    uninterrupted = WerewolfGame(tmp_path / "continuous", PlayerAgent())
    uninterrupted.create_game("standard", 102, game_id="resume")
    expected = asyncio.run(uninterrupted.run_game("resume"))
    assert actual == expected
    assert actual["winner"] in ("wolves", "villagers")
    assert asyncio.run(recovered.run_game("resume")) == actual
    eliminated = next(e for e in partial["events"] if e["kind"] == "dawn")
    after_dawn = [
        r
        for r in actual["deliveries"]
        if r["recipient"] == f"player:{eliminated['target']}"
    ]
    assert after_dawn[-1]["event_id"] == eliminated["id"]


def test_failed_request_is_audited_and_the_same_seat_resumes(tmp_path):
    """失败只产生请求回执，成功重试从原座位继续，开局观察只投递一次。"""

    class OfflinePlayer(PlayerAgent):
        async def decide(self, view, kind, legal_targets):
            error = RuntimeError("模型服务离线")
            error.calls = [{"input_message_count": 2, "total_tokens": None}]
            raise error

    engine = WerewolfGame(tmp_path, OfflinePlayer())
    engine.create_game("teaching", 1, game_id="failure")
    with pytest.raises(RuntimeError, match="离线"):
        asyncio.run(engine.run_game("failure"))
    failed = engine.export_replay("failure", public=False)
    attempt = failed["failed_attempts"][0]
    assert attempt["view"]["role"] == "wolf"
    assert attempt["calls"] == failed["failed_calls"]
    assert not failed["actions"]
    assert [r["message_type"] for r in failed["deliveries"]] == ["observation"] * 5 + [
        "request_action"
    ]
    retried = WerewolfGame(tmp_path, PlayerAgent())
    game = asyncio.run(retried.run_game("failure", max_steps=1))
    assert game["actions"][0]["seat"] == attempt["seat"]
    assert game["deliveries"][:6] == failed["deliveries"]
    assert game["deliveries"][6]["message_type"] == "request_action"
    assert sum(r["message_type"] == "submit_action" for r in game["deliveries"]) == 1


def test_two_runtimes_cannot_submit_for_the_same_game(tmp_path):
    """跨应用实例的同一对局只允许一个运行器推进，避免重复请求。"""

    async def race():
        entered, release = asyncio.Event(), asyncio.Event()

        class SlowPlayer(PlayerAgent):
            async def decide(self, view, kind, legal_targets):
                entered.set()
                await release.wait()
                return await super().decide(view, kind, legal_targets)

        first = WerewolfGame(tmp_path, SlowPlayer())
        first.create_game("standard", 3, game_id="race")
        task = asyncio.create_task(first.run_game("race", max_steps=1))
        try:
            await asyncio.wait_for(entered.wait(), timeout=5)
            with pytest.raises(GameBusyError):
                await WerewolfGame(tmp_path, PlayerAgent()).run_game(
                    "race", max_steps=1
                )
        finally:
            release.set()
        assert len((await task)["actions"]) == 1

    asyncio.run(race())
