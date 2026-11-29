"""从真实的 SDK 出站请求检查视角隔离、结构化动作和调用计量。"""

import asyncio
import json

import httpx
import pytest
from openai import AsyncOpenAI

from src.game import WerewolfGame
from src.memory import EventMemory, render_event
from src.model_client import ModelDecisionError, StructuredChatClient
from src.players import PlayerAgent
from src.schemas import GameEvent, PlayerView


def event(num, kind, text, actor=None, target=None, day=1, audience=None):
    """构造固定回合中的一条可见或受限事件。"""
    prefix = "H" if audience is not None else "E"
    return GameEvent(
        id=f"{prefix}{num:04d}",
        day=day,
        phase="speech",
        kind=kind,
        text=text,
        actor=actor,
        target=target,
        audience=audience,
    )


def seat_view(role="villager"):
    """同一局面含村民不可见的夜聊和个人笔记，供防泄露测试。"""
    return PlayerView(
        game_id="fixture",
        seat=2 if role == "villager" else 1,
        role=role,
        wolf_teammates=[] if role == "villager" else [4],
        personality="谨慎",
        alive=[1, 2, 3, 4, 5],
        day=2,
        phase="speech",
        events=[
            event(1, "wolf_chat", "夜聊测试口令 月鳗943", 1, audience=[1, 4]),
            event(2, "note", "私有测试口令 石榴582", 3, audience=[3]),
            event(3, "speech", "我今天更信任五号，需要听听他对票型的解释。", 3),
            event(4, "vote", "最终投给5号。", 3, 5),
            *[
                event(
                    n, "speech", f"今天{n}号记录谈到了另一位玩家，在下一轮继续观察。", 5
                )
                for n in range(5, 20)
            ],
            event(20, "speech", "未来测试口令 铜伞725", 1, day=3),
        ],
    )


def fake_client(actions, requests):
    """以可注入 HTTP 传输的真实 OpenAI SDK 捕获每次发出的消息。"""

    def respond(request):
        """为每个 SDK 请求顺序返回预设动作与用量。"""
        body = json.loads(request.content)
        requests.append(body)
        action = actions[min(len(requests) - 1, len(actions) - 1)]
        return httpx.Response(
            200,
            json={
                "id": f"response-{len(requests)}",
                "object": "chat.completion",
                "created": 1,
                "model": "test",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": action
                            if isinstance(action, str)
                            else json.dumps(action, ensure_ascii=False),
                            "reasoning_content": "不应进入回放的供应商思考内容",
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 20,
                    "completion_tokens": 7,
                    "total_tokens": 27,
                    "prompt_cache_hit_tokens": 3,
                },
            },
        )

    sdk = AsyncOpenAI(
        api_key="test-key-unused",
        base_url="https://test.invalid/v1",
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)),
    )
    return StructuredChatClient(sdk, "deepseek", "test")


def test_authorization_applies_before_ranking_and_prompt_generation():
    """两个记忆设置下，村民的实际 SDK 请求均看不到密聊、其他人笔记和未来内容。"""

    async def run():
        requests = []
        client = fake_client([{"text": "请说明投票理由。", "target": 2}], requests)
        try:
            for rag in (False, True):
                result = await PlayerAgent(
                    client, rag_enabled=rag, memory_budget=2000
                ).decide(seat_view(), "speech", [])
                sent = json.dumps(requests[-1], ensure_ascii=False)
                assert all(
                    word not in sent
                    for word in ["月鳗943", "石榴582", "铜伞725", "wolf_teammates"]
                )
                assert requests[-1]["messages"] == result.trace["messages"]
                assert result.trace["usage"]["total_tokens"] == 27
                assert "供应商思考内容" not in result.model_dump_json()
            wolf = await PlayerAgent(client, memory_budget=2000).decide(
                seat_view("wolf"), "night", [2, 3, 5]
            )
            assert "月鳗943" in json.dumps(wolf.trace["messages"], ensure_ascii=False)
            assert "石榴582" not in json.dumps(
                wolf.trace["messages"], ensure_ascii=False
            )
        finally:
            await client.aclose()

    asyncio.run(run())


def test_both_evidence_documents_under_same_budget():
    """相关席位的旧发言和选票能以同一字符预算进入输入，两项均可定位。"""
    view = seat_view()
    query = "核对3号昨天的发言和最后投票，引用原话。"
    budget = 175
    retrieved = EventMemory.select(view, query, rag_enabled=True, budget=budget)
    recent = EventMemory.select(view, query, rag_enabled=False, budget=budget)
    ids = {"E0003", "E0004"}
    assert len(retrieved.text) <= budget and len(recent.text) <= budget
    assert ids <= set(retrieved.retrieved_event_ids)
    assert not ids & {e.id for e in recent.events}
    response = asyncio.run(
        PlayerAgent(memory_budget=budget).decide(view, "speech", [], query=query)
    )
    assert (
        set(response.action.evidence_ids) == ids
        and "3号投给了5号" in response.action.text
    )


def test_changing_first_sealed_vote_cannot_change_later_voters_model_inputs(tmp_path):
    """只改变首票与私记，比较经 AutoGen 路由后其余四席实际发送给模型的消息。"""

    async def play_round(first_target):
        ballots = {1: first_target, 2: 5, 3: 5, 4: 5, 5: 1}
        responses, requests = [], []
        client = fake_client(responses, requests)
        try:
            app = WerewolfGame(
                tmp_path / str(first_target), PlayerAgent(client, memory_budget=5000)
            )
            initial = app.create_game("teaching", 102, "sealed-votes")
            villagers = {
                p["seat"] for p in initial["players"] if p["role"] == "villager"
            }
            responses.extend(
                [
                    *[
                        {"target": min(villagers), "text": "夜聊口令紫藤781"}
                        for _ in range(2)
                    ],
                    *[{"text": f"{seat}号公开发言。"} for seat in ballots],
                    *[
                        {"target": target, "reason": f"封票私签-{seat}-{target}"}
                        for seat, target in ballots.items()
                    ],
                ]
            )
            # 两次夜聊、黎明结算、五次发言、五张密封票。此时主持人刚收齐所有选票。
            before = await app.run_game("sealed-votes", max_steps=13)
            assert before["phase"] == "tally"
            assert not any(event["kind"] == "vote" for event in before["events"])
            assert len(requests) == 12
            vote_messages = []
            for request in requests:
                messages = request["messages"]
                payload = json.loads(messages[1]["content"])
                if payload["phase"] in ("speech", "vote"):
                    assert ("夜聊口令紫藤781" in payload["history"]) == (
                        payload["seat"] not in villagers
                    )
                if payload["phase"] == "vote":
                    assert "封票私签" not in payload["history"]
                    vote_messages.append(messages)
            assert len(vote_messages) == 5

            after = await app.run_game("sealed-votes", max_steps=1)
            revealed = after["deliveries"][len(before["deliveries"]) :]
            for seat in ballots:
                inbox = [
                    r["payload"]
                    for r in revealed
                    if r["message_type"] == "observation"
                    and r["recipient"] == f"player:{seat}"
                ]
                assert {
                    e["actor"]: e["target"] for e in inbox if e["kind"] == "vote"
                } == ballots
            return vote_messages
        finally:
            await client.aclose()

    async def run():
        first_votes_for_two = await play_round(2)
        first_votes_for_five = await play_round(5)
        assert first_votes_for_two[1:] == first_votes_for_five[1:]

    asyncio.run(run())


def test_invalid_public_citation_retried_and_metered():
    """模型提议用私有 ID 作白天证据时重新生成，统计包括首个失败请求。"""

    async def run():
        requests = []
        client = fake_client(
            [
                {"text": "公开团结。", "evidence_ids": ["H0001"]},
                {"text": "可以再听听票型。"},
            ],
            requests,
        )
        try:
            result = await PlayerAgent(client).decide(seat_view("wolf"), "speech", [])
            assert result.action.evidence_ids == []
            assert [c["success"] for c in result.trace["calls"]] == [False, True]
            assert result.trace["usage"]["total_tokens"] == 54
            assert result.trace["usage"]["cached_tokens"] == 6
        finally:
            await client.aclose()

    asyncio.run(run())


def test_exhausted_remote_output_never_becomes_scripted_action():
    """所有重试都投了非法号码时，错误持有每次调用的真实用量。"""

    async def run():
        requests = []
        client = fake_client([{"target": 99}], requests)
        try:
            with pytest.raises(ModelDecisionError) as recorded:
                await PlayerAgent(client).decide(seat_view(), "vote", [1, 3, 5])
            assert len(recorded.value.calls) == 3
            assert recorded.value.trace["usage"]["total_tokens"] == 81
            assert [
                recorded.value.trace["messages"][: c["input_message_count"]]
                for c in recorded.value.calls
            ] == [r["messages"] for r in requests]
            assert all(c["success"] is False for c in recorded.value.calls)
        finally:
            await client.aclose()

    asyncio.run(run())


def test_no_secret_in_role_or_personality_template():
    """玩家提示只按身份、性格与合法输入变化。"""
    wolf = asyncio.run(PlayerAgent().decide(seat_view("wolf"), "speech", []))
    villager = asyncio.run(PlayerAgent().decide(seat_view(), "speech", []))
    assert "你是狼人" in wolf.trace["messages"][0]["content"]
    assert "你是村民" in villager.trace["messages"][0]["content"]
    assert wolf.trace["calls"] == [] and villager.trace["usage"]["total_tokens"] == 0


def test_unquoted_canonical_evidence_ids_preserve_speech_and_vote():
    """修复供应商特定的裸编号格式时，原话、选票及引用顺序不会改变。"""

    async def run():
        requests = []
        raw = '{"text":"照录原话。","target":3,"evidence_ids":[E0003,"E0005",E0004]}'
        client = fake_client([raw], requests)
        try:
            result = await PlayerAgent(client, memory_budget=3000).decide(
                seat_view(), "vote", [3, 4]
            )
            assert result.action.text == "照录原话。" and result.action.target == 3
            assert result.action.evidence_ids == ["E0003", "E0005", "E0004"]
            assert len(result.trace["calls"]) == 1
            assert result.trace["calls"][0]["normalized_unquoted_evidence_ids"] == 2
        finally:
            await client.aclose()

    asyncio.run(run())


@pytest.mark.parametrize(
    "raw",
    ['{"text":E0003,"evidence_ids":[]}', '{"text":"可以","evidence_ids":[E0003A]}'],
)
def test_invalid_json_outside_canonical_id_array_requires_regeneration(raw):
    """拒绝更广泛的语法修复。反馈包括报错位置，下一次请求由模型自行改正。"""

    async def run():
        requests = []
        client = fake_client([raw, {"text": "请再说明。"}], requests)
        try:
            result = await PlayerAgent(client).decide(seat_view(), "speech", [])
            assert result.action.text == "请再说明。"
            assert len(requests) == 2
            assert "第1行第" in requests[1]["messages"][-1]["content"]
            assert "normalized_unquoted_evidence_ids" not in result.trace["calls"][0]
        finally:
            await client.aclose()

    asyncio.run(run())


@pytest.mark.parametrize(
    "role,kind,query",
    [
        ("seer", "seer_result", "历次查验与公开票型"),
        ("witch", "witch_action", "以前使用过什么药"),
        ("witch", "witch_status", "过去的药箱记录"),
        ("villager", "hunter_shot", "猎人上次开枪带走谁"),
    ],
)
def test_role_facts_can_be_retrieved_after_leaving_recent_history(role, kind, query):
    """早期神职事实能按问题召回，其他座位的私有记录始终不进入检索。"""
    seat = 2
    fact = event(
        1,
        kind,
        "猎人开枪" if kind == "hunter_shot" else "本席技能结算。",
        seat,
        audience=None if kind == "hunter_shot" else [seat],
    )
    foreign = event(2, "seer_result", "其他座位的秘密查验。", 1, audience=[1])
    later = [
        event(i, "speech", "我先听其他人说明自己的想法，再补充我的观点。", 3)
        for i in range(3, 20)
    ]
    view = seat_view().model_copy(
        update={
            "role": role,
            "seat": seat,
            "phase": role if role in ("witch", "seer") else "speech",
            "events": [fact, foreign, *later],
        }
    )
    budget = len(render_event(later[-1])) * 2 + 1
    recent = EventMemory.select(view, query, rag_enabled=False, budget=budget)
    result = EventMemory.select(view, query, rag_enabled=True, budget=budget)
    assert fact.id not in [e.id for e in recent.events]
    assert fact.id in result.retrieved_event_ids
    assert foreign.id not in [e.id for e in result.events]


def test_night_retry_explains_the_text_field_and_keeps_the_real_action():
    """夜间模型返回非字符串建议时，要求原玩家更正并保留两次调用记录。"""

    async def run():
        requests = []
        client = fake_client(
            [{"text": None, "target": 3}, {"text": "建议选3号。", "target": 3}],
            requests,
        )
        try:
            view = seat_view("wolf").model_copy(update={"phase": "night"})
            decision = await PlayerAgent(client).decide(view, "night", [3])
            feedback = requests[1]["messages"][-1]["content"]
            assert "text" in feedback and "双引号" in feedback
            assert decision.action.text == "建议选3号。" and decision.action.target == 3
            assert [call["success"] for call in decision.trace["calls"]] == [
                False,
                True,
            ]
        finally:
            await client.aclose()

    asyncio.run(run())
