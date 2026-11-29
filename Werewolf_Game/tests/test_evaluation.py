"""验证冻结输入的可比性、证据归属、玩家隐私和实际导出的公开回放。"""

import asyncio
import json
from copy import deepcopy

import pytest

from src.evaluation import (
    audit_information_boundaries,
    compare_memory,
    freeze_day_two,
    score_action,
    teaching_scene,
)
from src.game import WerewolfGame
from src.players import PlayerAgent


def test_controlled_ablation_has_equal_budget_and_no_gold_in_query():
    """两个模式只更换记忆选择方式，评分依据由场外保管。"""
    scene = teaching_scene()
    labels = scene["labels"]
    assert labels["speech_event_id"] not in scene["question"]
    assert labels["source_speech"] not in scene["question"]
    report = asyncio.run(compare_memory(scene, None, 310))
    recent, rag = report["arms"].values()
    for arm in (recent, rag):
        assert arm["trace"]["memory_chars"] <= 310
        assert arm["trace"]["memory_budget"] == 310
        assert arm["trace"]["usage"]["total_tokens"] == 0
    assert recent["trace"]["messages"][0] == rag["trace"]["messages"][0]
    baseline_input, rag_input = [
        json.loads(arm["trace"]["messages"][1]["content"]) for arm in (recent, rag)
    ]
    assert baseline_input.pop("history") != rag_input.pop("history")
    assert baseline_input == rag_input
    assert recent["metrics"]["gold_events_in_context"] < 2
    assert not recent["metrics"]["supported_answer"]
    assert rag["metrics"]["supported_answer"]


def test_citations_alone_cannot_validate_a_claim():
    """引用编号正确，仍须检验谁说了什么、谁投给谁。"""
    labels = teaching_scene()["labels"]
    ids = [labels["speech_event_id"], labels["vote_event_id"]]
    source = labels["source_speech"]
    for text in [
        f"4号说“{source}”。3号投给了5号。",
        f"3号说“{source}”。5号投给了3号。",
        f"3号说“{source}”。3号没有投给5号。",
        "3号说“这是一条与原话完全不同的说法”。3号投给了5号。",
    ]:
        scores = score_action({"text": text, "evidence_ids": ids}, ids, labels)
        assert scores["both_events_cited"] and not scores["supported_answer"]
    correct = {"text": f"3号说“{source}”。3号投给了5号。", "evidence_ids": ids}
    assert score_action(correct, ids, labels)["supported_answer"]
    assert not score_action(correct, ids[:1], labels)["supported_answer"]


def test_real_game_view_private_marker_and_public_projection(tmp_path):
    """在实际主持人和图中将标记写入夜聊；审计全部村民输入，并检出故意污染。"""
    marker = "WOLF_ONLY_CANARY_Q9147"

    class CanaryPlayer(PlayerAgent):
        """复用同一套提示生成，唯一注入点为夜晚选定后的狼队发言。"""

        async def decide(self, view, kind, legal_targets, **kwargs):
            """记录真实构建的提示，在裁判接纳夜聊之前加上唯一标记。"""
            result = await super().decide(view, kind, legal_targets, **kwargs)
            if kind == "night":
                result.action.text += marker
            return result

    game = WerewolfGame(tmp_path, CanaryPlayer())
    key = game.create_game("standard", 17)["game_id"]
    asyncio.run(game.run_game(key))
    full = game.export_replay(key, public=False)
    public = game.export_replay(key, public=True)
    scene = freeze_day_two(full)
    original = next(
        a for a in full["actions"] if a["id"] == scene["provenance"]["action_id"]
    )
    assert scene["view"] == original["view"]
    assert scene["view"]["day"] == 2 and scene["view"]["role"] == "villager"
    for field in ("source_speech", "source_vote"):
        assert scene["labels"][field] in [e["text"] for e in scene["view"]["events"]]
    assert marker not in json.dumps(public)
    audit = audit_information_boundaries(full, public, private_marker=marker)
    assert audit["passed"] and audit["villager_decisions_checked"] > 5
    assert audit["prompts_checked"] == audit["villager_decisions_checked"]
    assert not audit_information_boundaries(full, public, private_marker="ABSENT")[
        "passed"
    ]
    polluted = deepcopy(full)
    victim = next(a for a in polluted["actions"] if a["view"]["role"] == "villager")
    hidden = next(e for e in full["events"] if e["kind"] == "wolf_chat")
    victim["trace"]["retrieved_event_ids"].append(hidden["id"])
    victim["trace"]["messages"].append({"role": "user", "content": marker})
    contaminated_public = {**public, "events": [*public["events"], hidden]}
    failures = audit_information_boundaries(
        polluted, contaminated_public, private_marker=marker
    )
    assert not failures["passed"] and len(failures["violations"]) >= 2


def test_frozen_case_requires_recorded_second_day():
    """缺少真实视图时明确报错，避免将合成题当成实战结果。"""
    with pytest.raises(ValueError, match="回放"):
        freeze_day_two({"actions": []})


def test_request_audit_separates_retry_prefixes_and_unrecorded_failures():
    """已知的各次请求逐笔审计，旧失败、无法分辨前缀的早期重试明确计入缺口。"""
    scenario = teaching_scene()
    view = scenario["view"]
    seat = view["seat"]
    dialogue = [
        {"role": "system", "content": "村民"},
        {"role": "user", "content": "请公开发言"},
        {"role": "user", "content": "请选择合法格式"},
    ]
    trace = {
        "messages": dialogue,
        "included_event_ids": [],
        "retrieved_event_ids": [],
        "calls": [{"input_message_count": 2}, {}],
    }
    base = {"seat": seat, "view": view, "trace": trace}
    fresh_calls = [
        {"input_message_count": 2},
        {"input_message_count": 2},
        {"input_message_count": 3},
    ]
    archive = {
        "game_id": view["game_id"],
        "players": [{"seat": seat, "role": "villager"}],
        "events": [
            *view["events"],
            {
                "id": "H0001",
                "audience": [3, 4],
                "day": 1,
                "kind": "wolf_chat",
                "text": "只在夜间流转的狼队私聊唯一字符串",
            },
        ],
        "actions": [
            {"id": "A0001", **base},
            {
                "id": "A0002",
                **base,
                "trace": {**trace, "messages": dialogue[:2], "calls": [{}]},
            },
        ],
        "failed_attempts": [
            {"seat": seat, "calls": [{}, {}, {}]},
            {"id": "F0002", **base, "calls": fresh_calls},
        ],
    }
    audit = audit_information_boundaries(archive, None)
    assert (
        audit["accepted_villager_decisions"] == 2
        and audit["failed_villager_attempts"] == 2
    )
    assert audit["actual_model_requests"] == 9 and audit["failed_attempt_requests"] == 6
    assert (
        audit["verified_requests"] == 5
        and audit["verified_failed_attempt_requests"] == 3
    )
    assert audit["unverifiable_requests"] == 4 and not audit["coverage_complete"]
    assert not audit["passed"] and not audit["violations"]
    archive["failed_attempts"][1]["trace"] = {
        **trace,
        "messages": [
            *dialogue[:2],
            {"role": "user", "content": "禁止出现在村民提示的 H0001"},
        ],
    }
    broken = audit_information_boundaries(archive, None)
    failed_indices = [
        v.get("attempt") for v in broken["violations"] if v.get("record_id") == "F0002"
    ]
    assert 3 in failed_indices and 1 not in failed_indices and 2 not in failed_indices


def test_direct_address_quote_still_requires_correct_speaker_and_original_words():
    """现场发言可直接对席位说“你”，同时保留说话人和引文核验。"""
    from src.evaluation import _quotes_speaker

    words = "自己却只拿理由来定性，也没说怀疑谁"
    assert _quotes_speaker(f"请问3号：你第一天说“{words}”", 3, words)
    assert not _quotes_speaker(f"请问3号：5号第一天说“{words}”", 3, words)
    assert not _quotes_speaker("请问3号：你第一天说“另一段没有出现的话”", 3, words)
