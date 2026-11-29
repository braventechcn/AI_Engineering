"""主持规则、跨进程恢复和回放可见性验收。"""

import asyncio
import json

import pytest

from src.game import GameBusyError, WerewolfGame
from src.moderator import Moderator
from src.schemas import AgentDecision, PlayerAction


class TestPlayer:
    """测试席位始终输出已知动作，允许精确验证主持人胜负分支。"""

    __test__ = False

    def __init__(self, *, vote_wolves=False):
        self.wolves = set()
        self.vote_wolves = vote_wolves
        self.requests = []

    async def decide(self, view, kind, legal_targets):
        self.requests.append((view, kind))
        target = None
        if kind == "night":
            text = "狼队专用测试标记-W-314，讨论本轮提案"
            target = legal_targets[0]
        elif kind == "vote":
            text = ""
            target = next(
                (p for p in legal_targets if (p in self.wolves) == self.vote_wolves),
                legal_targets[0],
            )
        else:
            text = f"我是 {view.seat} 号，想听听其他人的判断。"
        action = PlayerAction(
            text=text,
            target=target,
            reason=f"{view.seat}号的私人备忘",
            evidence_ids=["E0001", "H0001"] if kind == "speech" else [],
        )
        return AgentDecision(action=action, trace={"usage": {"model": "test-only"}})


def setup_game(tmp_path, mode="teaching", *, vote_wolves=False):
    """创建一局，并将身份真值仅交给特定分支覆盖所用的测试玩家。"""
    agent = TestPlayer(vote_wolves=vote_wolves)
    engine = WerewolfGame(tmp_path, agent)
    game = engine.create_game(mode, seed=65, game_id="sample")
    agent.wolves = set(Moderator.living_wolves(game))
    return engine, agent


@pytest.mark.parametrize("vote_wolves,winner", [(True, "villagers"), (False, "wolves")])
def test_five_seat_teaching_victories(tmp_path, vote_wolves, winner):
    """教学平安夜后必有发言，村民与狼人分别通过实际图节点达成胜利。"""
    engine, _ = setup_game(tmp_path, vote_wolves=vote_wolves)
    final = asyncio.run(engine.run_game("sample"))
    assert final["winner"] == winner and final["phase"] == "finished"
    events = engine.export_replay("sample", public=True)["events"]
    assert next(e for e in events if e["kind"] == "dawn")["target"] is None
    assert [
        e["actor"] for e in events if e["kind"] == "speech" and e["day"] == 1
    ] == list(range(1, 6))
    assert events[-1]["kind"] == "game_over"


def test_eight_seats_visibility_ballot_and_public_replay(tmp_path):
    """验证玩家视角、未来事件、同轮密封选票、私有引用和死亡玩家的行动限制。"""
    engine, agent = setup_game(tmp_path, "standard")
    final = asyncio.run(engine.run_game("sample"))
    public = engine.export_replay("sample", public=True)
    full = engine.export_replay("sample", public=False)
    assert final["day"] >= 2
    assert "狼队专用测试标记" in json.dumps(full, ensure_ascii=False)
    assert "狼队专用测试标记" not in json.dumps(public, ensure_ascii=False)
    assert "私人备忘" not in json.dumps(public, ensure_ascii=False)
    assert {"actions", "failed_calls", "seed"}.isdisjoint(public)
    assert all("role" not in p for p in public["players"])
    assert [e["id"] for e in public["events"]] == [
        f"E{i:04d}" for i in range(1, len(public["events"]) + 1)
    ]
    assert full["actions"][1]["kind"] == "night"
    assert any(e["kind"] == "wolf_chat" for e in full["actions"][1]["view"]["events"])
    for view, kind in agent.requests:
        assert view.seat in view.alive
        assert all(
            e.day <= view.day and (e.audience is None or view.seat in e.audience)
            for e in view.events
        )
        if view.role == "villager":
            assert not view.wolf_teammates
            assert "狼队专用测试标记" not in view.model_dump_json()
        if kind == "vote":
            assert not any(e.day == view.day and e.kind == "vote" for e in view.events)
    assert all(
        a["action"]["evidence_ids"] == ["E0001"]
        for a in full["actions"]
        if a["kind"] == "speech"
    )
    assert len(full["actions"]) == len(agent.requests)


def test_tied_ballots_one_revote_then_no_exile(tmp_path):
    """所有玩家互投形成平票，两次结算均公开票型，随后进入下一夜。"""
    engine, _ = setup_game(tmp_path)
    game = engine.get_game("sample")
    cycle = {str(p): p % 5 + 1 for p in game["alive"]}
    game.update(phase="tally", pending=cycle)
    Moderator.resolve_votes(game)
    assert game["phase"] == "vote" and game["revote"]
    assert set(game["candidates"]) == set(game["alive"])
    assert 1 not in Moderator.next_player(game, "vote")[1]
    game.update(phase="tally", pending=cycle)
    Moderator.resolve_votes(game)
    assert game["phase"] == "night" and game["day"] == 2 and len(game["alive"]) == 5
    assert len([e for e in game["events"] if e["kind"] == "vote"]) == 10
    assert sum(e["kind"] == "vote_tie" for e in game["events"]) == 2


def test_resume_mid_ballot_never_repeats_accepted_actions(tmp_path):
    """用新的应用实例恢复已收一票的游戏，并核对动作、投票和对局幂等性。"""
    engine, previous = setup_game(tmp_path)
    state = asyncio.run(engine.run_game("sample", max_steps=9))
    assert state["phase"] == "vote" and len(state["pending"]) == 1
    assert not any(e["kind"] == "vote" for e in state["events"])
    before = len(previous.requests)
    next_player = TestPlayer()
    next_player.wolves = previous.wolves
    recovered = WerewolfGame(tmp_path, next_player)
    final = asyncio.run(recovered.run_game("sample"))
    assert len(final["actions"]) == len(next_player.requests) + before
    assert final["actions"][:before] == state["actions"]
    assert asyncio.run(recovered.run_game("sample")) == final
    with pytest.raises(ValueError, match="ID 已存在"):
        recovered.create_game("teaching", seed=55, game_id="sample")


def test_failed_turn_preserves_cost_and_retries_same_seat(tmp_path):
    """模型返回非法目标时保留调用记录，新实例从同一席位恢复。"""

    class InvalidPlayer:
        async def decide(self, view, kind, legal_targets):
            return AgentDecision(
                action=PlayerAction(text="测试", target=view.seat),
                trace={"calls": [{"prompt_tokens": 17}]},
            )

    engine = WerewolfGame(tmp_path, InvalidPlayer())
    engine.create_game("teaching", seed=10, game_id="failed")
    with pytest.raises(ValueError, match="非法目标"):
        asyncio.run(engine.run_game("failed"))
    failed = engine.export_replay("failed", public=False)
    assert not failed["actions"] and failed["failed_calls"] == [{"prompt_tokens": 17}]
    attempt = failed["failed_attempts"][0]
    assert attempt["id"] == "F0001" and attempt["view"]["seat"] == attempt["seat"]
    assert attempt["trace"]["calls"] == attempt["calls"]
    resumed = WerewolfGame(tmp_path, TestPlayer())
    final = asyncio.run(resumed.run_game("failed", max_steps=1))
    assert final["actions"][0]["seat"] == failed["failed_attempts"][0]["seat"]


def test_terminal_error_trace_is_referee_only(tmp_path):
    """已发出的请求仍可逐次还原；连同私有视角仅进入裁判回放。"""

    class ExhaustedPlayer:
        async def decide(self, view, kind, legal_targets):
            error = RuntimeError("exhausted")
            error.calls = [{"input_message_count": 1}, {"input_message_count": 2}]
            error.trace = {
                "messages": [
                    {"role": "system", "content": "private-marker"},
                    {"role": "user", "content": "retry"},
                ],
                "calls": error.calls,
            }
            raise error

    engine = WerewolfGame(tmp_path, ExhaustedPlayer())
    engine.create_game("teaching", seed=9, game_id="terminal")
    with pytest.raises(RuntimeError, match="exhausted"):
        asyncio.run(engine.run_game("terminal"))
    attempt = engine.export_replay("terminal", public=False)["failed_attempts"][0]
    assert [
        len(attempt["trace"]["messages"][: call["input_message_count"]])
        for call in attempt["calls"]
    ] == [1, 2]
    assert attempt["legal_targets"] and attempt["view"]["role"] == "wolf"
    public = engine.export_replay("terminal", public=True)
    assert (
        "private-marker" not in json.dumps(public) and "failed_attempts" not in public
    )


def test_concurrent_runs_are_exclusive(tmp_path):
    """同时启动两个运行器时，只有取得写入锁的一个能提交相应行动。"""

    async def race():
        entered, release = asyncio.Event(), asyncio.Event()

        class SlowPlayer(TestPlayer):
            async def decide(self, view, kind, legal_targets):
                entered.set()
                await release.wait()
                return await super().decide(view, kind, legal_targets)

        first = WerewolfGame(tmp_path, SlowPlayer())
        first.create_game("teaching", seed=3, game_id="race")
        task = asyncio.create_task(first.run_game("race", max_steps=1))
        try:
            await asyncio.wait_for(entered.wait(), timeout=5)
            with pytest.raises(GameBusyError):
                await WerewolfGame(tmp_path, TestPlayer()).run_game("race", max_steps=1)
        finally:
            release.set()
        assert len((await task)["actions"]) == 1

    asyncio.run(race())
