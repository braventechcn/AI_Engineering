"""实时牌桌的公开步进与裁判工作存档隔离。"""

import asyncio

import pytest

from src.game import GameBusyError, WerewolfGame
from src.players import PlayerAgent


def test_duplicate_click_and_refresh_during_sealed_vote(tmp_path):
    """投票过程中重连仍读旧牌桌；两次点击同一游标只能揭晓一次。"""

    waiting, release = asyncio.Event(), asyncio.Event()

    class PausedVoter(PlayerAgent):
        async def decide(self, view, kind, legal_targets):
            """暂停在第二张选票，让另一个用户同时读取并操作这桌。"""
            if kind == "vote" and view.seat == 2 and view.day == 1:
                waiting.set()
                await release.wait()
            return await super().decide(view, kind, legal_targets)

    async def play():
        table = WerewolfGame(tmp_path, PausedVoter())
        table.create_game("teaching", 42, "live", settings={"interactive": True})
        table.create_game("teaching", 42, "cli")
        assert [r["game_id"] for r in table.store.list_active()] == ["live"]
        with pytest.raises(KeyError):
            table.get_public_state("cli")
        with pytest.raises(KeyError):
            await table.advance_public("cli", "E0001")
        game = table.get_public_state("live")
        assert [e["kind"] for e in game["events"]] == ["game_opened"]
        while game["phase"] != "vote":
            game = await table.advance_public("live", game["events"][-1]["id"])
        cursor = game["events"][-1]["id"]
        action = asyncio.create_task(table.advance_public("live", cursor))
        await asyncio.wait_for(waiting.wait(), 5)
        second_tab = WerewolfGame(tmp_path, PlayerAgent())
        try:
            assert second_tab.get_game("live")["pending"]  # 裁判已收到第一张票。
            assert second_tab.get_public_state("live") == game
            with pytest.raises(GameBusyError):
                await second_tab.advance_public("live", cursor)
        finally:
            release.set()
        published = await action
        assert sum(e["kind"] == "vote" for e in published["events"]) == 5
        saved = second_tab.get_game("live")
        assert await second_tab.advance_public("live", cursor) == published
        assert second_tab.get_game("live") == saved

    asyncio.run(play())


def test_resume_after_interruption_between_exile_and_hunter_response(tmp_path):
    """猎人尚未应答时，公开票型、出局名单和阶段都停在上一个已发布边界。"""

    class OfflineHunter(PlayerAgent):
        async def decide(self, view, kind, legal_targets):
            """在放逐与猎人结算之间模拟模型中断。"""
            if kind == "hunter":
                raise ConnectionError("temporarily offline")
            return await super().decide(view, kind, legal_targets)

    async def play():
        engine = WerewolfGame(tmp_path, OfflineHunter())
        roles = ["seer", "witch", "hunter"]
        engine.create_game(
            "standard",
            2,
            "advanced-table",
            settings={"interactive": True},
            special_roles=roles,
        )
        assert engine.store.list_active()[0]["special_roles"] == roles
        public = engine.get_public_state("advanced-table")
        with pytest.raises(ConnectionError):
            while public["winner"] is None:
                cursor = public["events"][-1]["id"]
                public = await engine.advance_public("advanced-table", cursor)
        saved = engine.get_game("advanced-table")
        assert saved["phase"] == "hunter" and saved["winner"] is None
        reopened = WerewolfGame(tmp_path, PlayerAgent())
        assert reopened.get_public_state("advanced-table") == public
        after = await reopened.advance_public("advanced-table", cursor)
        batch = after["events"][len(public["events"]) :]
        assert [e["kind"] for e in batch][-2:] == ["exile", "hunter_shot"]
        assert after["events"][-1]["target"] not in after["alive"]
        while after["winner"] is None:
            after = await reopened.advance_public(
                "advanced-table", after["events"][-1]["id"]
            )
        assert reopened.store.list_active() == []
        assert after == reopened.export_replay("advanced-table", public=True)
        assert (
            await reopened.advance_public("advanced-table", after["events"][-1]["id"])
            == after
        )

    asyncio.run(play())
