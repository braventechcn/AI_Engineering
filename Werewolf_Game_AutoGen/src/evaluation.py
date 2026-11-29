"""冻结第二天的一次发言，用相同问题、视角和记忆字符上限比较两种检索策略。"""

import argparse
import asyncio
import json
import re
from pathlib import Path

from .model_client import StructuredChatClient
from .players import PlayerAgent
from .replays import validate_game_id, write_json
from .schemas import GameEvent, PlayerView

DEFAULT_OUTPUT = (
    Path(__file__).resolve().parents[2]
    / "data"
    / "werewolf_game_autogen"
    / "evaluation"
)


def _scene(
    view: PlayerView, speech: GameEvent, vote: GameEvent, provenance: dict
) -> dict:
    """把可见输入与仅供评分程序读取的原始标签分开保存。"""
    seat = speech.actor
    return {
        "provenance": provenance,
        "view": view.model_dump(mode="json"),
        "question": (
            f"请向{seat}号追问。用「{seat}号说“……”」引用该玩家第一天发言中连续至少八个字的原话，"
            f"再用「{seat}号投给了几号」说明第一天最终公开的票型，引用可核实这两件事的事件 ID。"
            "证据找不到请说明；仅凭态度和票型不足以断定阵营。"
        ),
        "labels": {
            "subject_seat": seat,
            "voted_for": vote.target,
            "speech_event_id": speech.id,
            "vote_event_id": vote.id,
            "source_speech": speech.text,
            "source_vote": vote.text,
        },
    }


def freeze_day_two(replay: dict) -> dict:
    """取第二天首个合格村民的决策前视图，复盘一名有发言和票型的存活对手。"""
    for record in replay.get("actions", []):
        if record.get("kind") != "speech" or record.get("day") != 2:
            continue
        view = PlayerView.model_validate(record["view"])
        if view.role != "villager" or view.day != 2:
            continue
        events = [
            event for event in view.events if event.day == 1 and event.audience is None
        ]
        for seat in sorted(set(view.alive) - {view.seat}):
            speech = next(
                (
                    e
                    for e in events
                    if e.actor == seat
                    and e.kind == "speech"
                    and len(_normalize_text(e.text)) >= 8
                ),
                None,
            )
            vote = next(
                (
                    e
                    for e in reversed(events)
                    if e.actor == seat and e.kind == "vote" and e.target is not None
                ),
                None,
            )
            if speech is not None and vote is not None:
                return _scene(
                    view,
                    speech,
                    vote,
                    {
                        "kind": "replay",
                        "game_id": view.game_id,
                        "action_id": record["id"],
                        "selection": "第二天首个合格村民发言输入，取有首日发言和有效票的最小其他存活座位。只依据历史选样。",
                    },
                )
    raise ValueError(
        "完整回放需要第二天村民的发言前视图，以及其他存活玩家的首日发言与有效选票。"
    )


def teaching_scene() -> dict:
    """构造一份注明来源的教学样例，3 号先公开支持 5 号，后来将票投给 5 号。"""
    events: list[GameEvent] = []

    def add(
        day: int, kind: str, actor: int | None, text: str, target: int | None = None
    ) -> GameEvent:
        """按发生顺序添加公开事件。"""
        event = GameEvent(
            id=f"E{len(events) + 1:04d}",
            day=day,
            phase="day",
            kind=kind,
            actor=actor,
            text=text,
            target=target,
            audience=None,
        )
        events.append(event)
        return event

    add(1, "dawn", None, "天亮了，8号夜间出局，存活玩家按座位依次发言。", 8)
    add(1, "speech", 1, "我暂时无法判断，想先听听大家的理由。")
    add(1, "speech", 2, "我会记住大家暂时信任谁，明天核对实际票型。")
    speech = add(1, "speech", 3, "我今天最信任的是五号，现有信息不足以支持把票投给他。")
    add(1, "speech", 4, "听到的看法比较分散，我先记下发言顺序。")
    add(1, "speech", 5, "希望投票前能够再说一遍各自的依据。")
    add(1, "speech", 6, "请大家给出可以核实的观察。")
    add(1, "speech", 7, "第一天的信息很少，我会独立判断。")
    vote = add(1, "vote", 3, "3号投给了5号。", 5)
    for seat, target in [(1, 7), (2, 7), (4, 7), (5, 7), (6, 4), (7, 6)]:
        add(1, "vote", seat, f"{seat}号投给了{target}号。", target)
    add(1, "exile", None, "投票结算，7号出局。", 7)
    add(2, "dawn", None, "天亮了，6号在夜间出局，进入发言环节。", 6)
    add(2, "speech", 1, "目前仍有不确定的地方，我想听其他人谈谈昨天的线索。")
    view = PlayerView(
        game_id="teaching-day-two",
        day=2,
        phase="speech",
        seat=2,
        role="villager",
        personality="谨慎、会追问前言和后续行动",
        alive=[1, 2, 3, 4, 5],
        wolf_teammates=[],
        events=events,
    )
    return _scene(
        view,
        speech,
        vote,
        {
            "kind": "synthetic",
            "game_id": view.game_id,
            "selection": "手工构造的教学样例，与实战回放分开保存。",
        },
    )


def _normalize_text(text: str) -> str:
    """核对直接引语时忽略标点和空白，保留字词顺序。"""
    return "".join(re.findall(r"\w+", text)).casefold()


def _reports_vote(text: str, subject: int, target: int) -> bool:
    """核对明确的投票人和目标，排除引语、否定和猜测。"""
    narration = re.sub(r'“[^”]*”|「[^」]*」|"[^"]*"|『[^』]*』', "", text)
    pattern = (
        rf"(?<!\d){subject}\s*号(?:玩家)?(?:在|第一天|当天|昨天|最后|最终|实际|的|白天|公开|投票时|则|却|还是|又|把票|将票|选择|了|\s|[，,])*"
        rf"(?:投(?:票)?(?:给|向|了)|投的是|投给的是)(?:了)?\s*{target}\s*号"
    )
    for match in re.finditer(pattern, narration):
        prefix = narration[: match.start()].rstrip()
        suffix = narration[match.end() :].lstrip()
        if prefix.endswith(("不是", "并非", "可能是", "假设", "是否", "猜测", "怀疑")):
            continue
        if suffix.startswith(("吗", "么", "？", "?")):
            continue
        return True
    return False


def _quotes_speaker(text: str, subject: int, source_text: str) -> bool:
    """要求原发言人、直接引述和原文中连续出现的八个字均可核实。"""
    source = _normalize_text(source_text)
    pattern = (
        rf"(?<!\d){subject}\s*号(?:玩家)?(?:\s*[，,：:]\s*你)?(?:在|第一天|当天|昨天|当时|曾经|曾|的|发言中|明确|公开|原话|的确|还|是|\s)*"
        r'(?:说(?:过|道|了)?|表示|提到|称|发言(?:是|为)?|原话(?:是|为)?)[\s：:,，]*[“「"『]([^”」"』]+)[”」"』]'
    )
    return any(
        len(q) >= 8 and q in source
        for q in (_normalize_text(m.group(1)) for m in re.finditer(pattern, text))
    )


def score_action(action: dict, included_ids: list[str], labels: dict) -> dict:
    """分别衡量证据可见、引用命中以及陈述中的原话和投票人归属。"""
    expected = {labels["speech_event_id"], labels["vote_event_id"]}
    included, cited = set(included_ids), set(action["evidence_ids"])
    vote = _reports_vote(action["text"], labels["subject_seat"], labels["voted_for"])
    quote = _quotes_speaker(
        action["text"], labels["subject_seat"], labels["source_speech"]
    )
    return {
        "gold_events_in_context": len(expected & included),
        "gold_event_count": len(expected),
        "both_events_in_context": expected <= included,
        "both_events_cited": expected <= cited,
        "all_citations_in_context": cited <= included,
        "speaker_and_quote_match": quote,
        "voter_and_target_match": vote,
        "supported_answer": expected <= included
        and expected <= cited
        and cited <= included
        and vote
        and quote,
    }


def _visible_ids(view: PlayerView, ledger: dict) -> set[str]:
    """以裁判原始记录核验视图中每个 ID 的时间与读者权限。"""
    return {
        event.id
        for event in view.events
        if (source := ledger.get(event.id)) is not None
        and source["day"] <= view.day
        and (source["audience"] is None or view.seat in source["audience"])
    }


def _check_prompt(
    messages: list[dict],
    allowed: set[str],
    hidden_ids: set[str],
    hidden_texts: list[str],
    private_marker: str | None,
) -> list[str]:
    """检查一次请求所含的实际文本与来源 ID。"""
    prompt = "\n".join(str(message["content"]) for message in messages)
    explicit = set(re.findall(r"(?<!\w)[EH][0-9]{4,}(?!\d)", prompt, re.ASCII))
    problems = []
    if '"wolf_teammates"' in prompt:
        problems.append("村民提示包含狼队队友字段")
    if explicit & (hidden_ids - allowed):
        problems.append("提示包含不可见事件编号")
    if any(text in prompt for text in hidden_texts):
        problems.append("提示含未公开的夜聊原文")
    if private_marker and private_marker in prompt:
        problems.append("提示含私聊测试标记")
    return problems


def audit_information_boundaries(
    full_replay: dict, public_replay: dict | None, *, private_marker: str | None = None
) -> dict:
    """分别审查已提交动作、终止失败调用、每笔实际发送的提示，以及独立公开导出。"""
    ledger = {event["id"]: event for event in full_replay["events"]}
    chats = {k: e["text"] for k, e in ledger.items() if e["kind"] == "wolf_chat"}
    ledger_ids = set(ledger)
    roles = {p["seat"]: p["role"] for p in full_replay.get("players", [])}
    counts = dict(
        accepted_villager_decisions=0,
        failed_villager_attempts=0,
        actual_model_requests=0,
        verified_requests=0,
        unverifiable_requests=0,
        failed_attempt_requests=0,
        verified_failed_attempt_requests=0,
        unverified_decision_inputs=0,
        prompts_checked=0,
    )
    issues, gaps = [], []
    for source, records in (
        ("accepted", full_replay["actions"]),
        ("failed", full_replay.get("failed_attempts", [])),
    ):
        for index, record in enumerate(records, 1):
            raw_view = record.get("view")
            role = roles.get(record["seat"], raw_view and raw_view["role"])
            if role != "villager":
                continue
            ref = record.get("id") or f"legacy-{source}-{index}"
            failed = source == "failed"
            counts[
                "failed_villager_attempts" if failed else "accepted_villager_decisions"
            ] += 1
            trace = record.get("trace") or {}
            calls = (
                record.get("calls", trace.get("calls", []))
                if failed
                else trace.get("calls", [])
            )
            counts["actual_model_requests"] += len(calls)
            if failed:
                counts["failed_attempt_requests"] += len(calls)
            messages = trace.get("messages") or []
            if not raw_view or not messages:
                counts["unverified_decision_inputs"] += 1
                counts["unverifiable_requests"] += len(calls)
                gaps.append(
                    {
                        "record_id": ref,
                        "requests": len(calls),
                        "reason": "缺少当时的玩家视图或记录的模型输入",
                    }
                )
                continue
            counts["prompts_checked"] += 1
            view = PlayerView.model_validate(raw_view)
            visible_ids = {e.id for e in view.events}
            allowed = _visible_ids(view, ledger)
            selected = set(trace.get("included_event_ids", [])) | set(
                trace.get("retrieved_event_ids", [])
            )
            problems = []
            if (
                view.role != "villager"
                or view.wolf_teammates
                or visible_ids != allowed
                or visible_ids & chats.keys()
            ):
                problems.append("村民视图含越权事件、身份或队友")
            if not selected <= allowed:
                problems.append("上下文或检索含未授权事件")
            visible_text = "\n".join(e.text for e in view.events)
            hidden_texts = [
                text
                for text in chats.values()
                if len(text) >= 10 and text not in visible_text
            ]
            problems += _check_prompt(
                messages, allowed, ledger_ids, hidden_texts, private_marker
            )
            if problems:
                issues.append({"record_id": ref, "problems": problems})
            for i, call in enumerate(calls, 1):
                length = call.get("input_message_count")
                if length is None and len(calls) == 1:
                    # 只发生一次请求，无前一轮重试或纠错提示需要区分。
                    length = len(messages)
                if type(length) is not int or not 1 <= length <= len(messages):
                    counts["unverifiable_requests"] += 1
                    gaps.append(
                        {
                            "record_id": ref,
                            "attempt": i,
                            "requests": 1,
                            "reason": "缺少此笔发送时的有效消息前缀长度",
                        }
                    )
                    continue
                counts["verified_requests"] += 1
                if failed:
                    counts["verified_failed_attempt_requests"] += 1
                request_issues = _check_prompt(
                    messages[:length], allowed, ledger_ids, hidden_texts, private_marker
                )
                if request_issues:
                    issues.append(
                        {"record_id": ref, "attempt": i, "problems": request_issues}
                    )
    if private_marker and not any(private_marker in text for text in chats.values()):
        issues.append({"scope": "wolf_chat", "problem": "指定标记未出现在实际狼队夜聊"})
    if public_replay is not None:
        public_text = json.dumps(public_replay, ensure_ascii=False)
        if (
            public_replay["events"]
            != [e for e in ledger.values() if e["audience"] is None]
            or public_replay.get("game_id") != full_replay.get("game_id")
            or "seed" in public_replay
            or "actions" in public_replay
            or any("role" in p for p in public_replay.get("players", []))
            or any(k in public_text for k in ('"wolf_teammates"', '"messages"'))
        ):
            issues.append(
                {
                    "scope": "public_replay",
                    "problem": "公开回放与公共事件不一致或含裁判字段",
                }
            )
        if private_marker and private_marker in public_text:
            issues.append(
                {"scope": "public_replay", "problem": "公开回放含私聊测试标记"}
            )
    return {
        **counts,
        "villager_decisions_checked": counts["accepted_villager_decisions"],
        "wolf_chat_events": len(chats),
        "public_export_checked": public_replay is not None,
        "coverage_complete": not gaps,
        "coverage_gaps": gaps,
        "violations": issues,
        "passed": bool(counts["prompts_checked"] and chats and not issues and not gaps),
    }


async def compare_memory(
    scene: dict, client: StructuredChatClient | None, budget: int
) -> dict:
    """在同一个冻结输入上各发言一次。标签只供评分，两组都记录实际发出的提示。"""
    view = PlayerView.model_validate(scene["view"])
    arms = {}
    for mode, enabled in (("recent_only", False), ("rag", True)):
        player = PlayerAgent(client, rag_enabled=enabled, memory_budget=budget)
        decision = await player.decide(
            view.model_copy(deep=True), "speech", [], query=scene["question"]
        )
        action = decision.action.model_dump(mode="json")
        trace = decision.trace
        arms[mode] = {
            "action": action,
            "trace": trace,
            "metrics": score_action(
                action, trace["included_event_ids"], scene["labels"]
            ),
        }
    return {
        "game_id": view.game_id,
        "day": view.day,
        "seat": view.seat,
        "provenance": scene["provenance"],
        "memory_budget_chars_per_arm": budget,
        "model": client.model if client else "scripted",
        "provider": client.provider if client else "local",
        "measurement": "两组共用一个冻结视图、问题、模型和历史字符上限。tokens 统计实际用量，各组输入的实际长度允许不同。一局的一次发言不估计阵营胜率。",
        "grading": "用直接引语与明确投票句严格核对归属，表达不同而语义正确的结果可结合 trace 及原文复核。",
        "arms": arms,
    }


def public_evaluation(game: dict, scene: dict, result: dict) -> dict:
    """发布同一局的可验证证据、两组发言及用量，只保留可公开的事件编号。"""
    public_events = {event["id"]: event for event in game["events"]}
    labels = scene["labels"]
    evidence = [
        public_events[labels[key]] for key in ("speech_event_id", "vote_event_id")
    ]
    return {
        "day": result["day"],
        "seat": result["seat"],
        "question": scene["question"],
        "model": result["model"],
        "provider": result["provider"],
        "memory_budget": result["memory_budget_chars_per_arm"],
        "evidence": evidence,
        "arms": {
            name: {
                "text": arm["action"]["text"],
                "included_public_ids": [
                    key
                    for key in arm["trace"]["included_event_ids"]
                    if key in public_events
                ],
                "retrieved_public_ids": [
                    key
                    for key in arm["trace"]["retrieved_event_ids"]
                    if key in public_events
                ],
                "citations": [
                    e for e in arm["action"]["evidence_ids"] if e in public_events
                ],
                "metrics": {
                    key: arm["metrics"][key]
                    for key in (
                        "gold_events_in_context",
                        "both_events_cited",
                        "supported_answer",
                    )
                },
                "memory_chars": arm["trace"]["memory_chars"],
            }
            for name in ("recent_only", "rag")
            for arm in (result["arms"][name],)
        },
    }


def cached_evaluation(data_dir: Path, game: dict) -> dict | None:
    """读取本局报告和兼容的旧全局报告，若有真实模型样例优先返回。"""
    local = None
    game_id = game["game_id"]
    base = data_dir / "evaluation"
    for directory in (base / game_id, base):
        try:
            scene = json.loads(
                (directory / "day2_scene.json").read_text(encoding="utf-8")
            )
            result = json.loads(
                (directory / "rag_comparison.json").read_text(encoding="utf-8")
            )
            if (
                result["game_id"] != game_id
                or scene["view"]["game_id"] != game_id
                or scene["provenance"].get("kind") != "replay"
                or scene["provenance"] != result["provenance"]
                or scene["view"]["seat"] != result["seat"]
                or scene["view"]["day"] != result["day"]
            ):
                continue
            report = public_evaluation(game, scene, result)
            if report["provider"] != "local":
                return report
            if local is None:
                local = report
        except (FileNotFoundError, ValueError, KeyError, TypeError):
            continue
    return local


async def run_evaluation(args: argparse.Namespace) -> dict:
    """从实际回放或明确标记的教学样例生成冻结场景和对照结果。"""
    audit = None
    if args.fixture:
        scene = teaching_scene()
    else:
        full = json.loads(args.replay.read_text(encoding="utf-8"))
        public = (
            json.loads(args.public_replay.read_text(encoding="utf-8"))
            if args.public_replay
            else None
        )
        scene = freeze_day_two(full)
        audit = audit_information_boundaries(full, public)
    # 显式目录用于自定义实验，默认以对局编号隔离生成结果。
    directory = args.output_dir or DEFAULT_OUTPUT / (
        "fixtures" if args.fixture else validate_game_id(scene["view"]["game_id"])
    )
    client = (
        StructuredChatClient.from_env(provider=args.provider, model=args.model)
        if args.provider != "local"
        else None
    )
    try:
        report = await compare_memory(scene, client, args.budget)
    finally:
        if client is not None:
            await client.aclose()
    if audit is not None:
        report["privacy_audit"] = audit
    write_json(directory / "day2_scene.json", scene)
    write_json(directory / "rag_comparison.json", report)
    return report


def main() -> None:
    """执行一次带标注的 RAG 对照并显示简短评分。"""
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--replay", type=Path, help="含发言前视图的完整回放")
    source.add_argument("--fixture", action="store_true", help="选择合成教学样例")
    parser.add_argument(
        "--public-replay", type=Path, help="同一局的公开回放，供信息隔离审计"
    )
    parser.add_argument("--output-dir", type=Path, help="覆盖按对局编号划分的评估目录")
    parser.add_argument(
        "--provider", choices=["local", "glm", "deepseek"], default="local"
    )
    parser.add_argument("--model")
    parser.add_argument(
        "--budget", type=int, default=420, help="两组共同的记忆字符上限"
    )
    args = parser.parse_args()
    if args.budget <= 0:
        parser.error("--budget 必须为正数")
    report = asyncio.run(run_evaluation(args))
    print(
        json.dumps(
            {mode: arm["metrics"] for mode, arm in report["arms"].items()},
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
