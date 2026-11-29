"""跨框架对照：按每张选票的轮次审查决策输入，再核对实际收到的 AutoGen 消息。"""

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from .evaluation import audit_information_boundaries


def _ballot_groups(records: list, *, event: bool = False) -> dict:
    """按同一投票人当日的第几次投票分组，独立识别首投和复投。"""
    groups = defaultdict(dict)
    counts = Counter()
    for row in records:
        if row["kind"] != "vote":
            continue
        day, seat = row["day"], row["actor" if event else "seat"]
        counts[day, seat] += 1
        groups[day, counts[day, seat]][seat] = row
    return dict(groups)


def _check_ballot_input(
    record: dict, forbidden: list, markers: dict
) -> tuple[int, list]:
    """检查投票时的视图、检索来源与每笔实际 API 消息，含纠错重试。"""
    view, trace = record.get("view") or {}, record.get("trace") or {}
    problems = []
    messages = trace.get("messages", [])
    calls = record.get("calls") or trace.get("calls", [])
    if len(messages) < 2 or not view:
        return 0, ["缺少投票时的视图或决策输入"]
    hidden_ids = {e["id"] for e in forbidden}
    visible_events = view.get("events", [])
    visible_texts = {e["text"] for e in visible_events}
    selected = set(trace.get("included_event_ids", [])) | set(
        trace.get("retrieved_event_ids", [])
    )
    if hidden_ids & ({e["id"] for e in visible_events} | selected):
        problems.append("投票视图或记忆检索包含未揭晓的票")
    if any(
        e["audience"] is not None and record["seat"] not in e["audience"]
        for e in visible_events
    ):
        problems.append("投票视图含其他席位的私人记录")
    if set(view) - {
        "game_id",
        "seat",
        "role",
        "personality",
        "day",
        "phase",
        "alive",
        "events",
        "wolf_teammates",
    }:
        problems.append("投票视图含额外的裁判状态")
    try:
        payload = json.loads(messages[1]["content"])
    except (TypeError, ValueError, KeyError):
        return 0, ["无法重建该次投票的模型输入"]
    if not isinstance(payload, dict) or set(payload) - {
        "seat",
        "personality",
        "day",
        "phase",
        "alive",
        "legal_targets",
        "topic",
        "history",
        "rules",
        "wolf_teammates",
    }:
        problems.append("投票请求含额外的裁判状态")
    hidden_texts = {e["text"] for e in forbidden if e["text"] not in visible_texts}
    hidden_markers = [
        marker for seat, marker in markers.items() if seat != record["seat"]
    ]
    verified = 0
    # 本地策略记录构造的提示但不发送请求。远程策略检查逐次实际发送的前缀。
    lengths = []
    for call in calls:
        length = call.get(
            "input_message_count", len(messages) if len(calls) == 1 else None
        )
        if type(length) is not int or not 1 <= length <= len(messages):
            problems.append("模型调用缺少有效的消息前缀")
        else:
            verified += 1
            lengths.append(length)
    for length in set([len(messages), *lengths]):
        text = "\n".join(str(m["content"]) for m in messages[:length])
        if hidden_ids & set(re.findall(r"[EH]\d{4,}", text)) or any(
            t in text for t in hidden_texts
        ):
            problems.append("投票提示含未揭晓的票")
        if any(
            marker in text or any(marker in e["text"] for e in visible_events)
            for marker in hidden_markers
        ):
            problems.append("投票输入含其他席位的密封标记")
    return verified, sorted(set(problems))


def audit_ballots(replay: dict, *, private_markers: dict | None = None) -> dict:
    """核对每一轮全体投票人的可见信息和最终公开的投票人、目标。"""
    submissions = _ballot_groups(replay["actions"])
    reveals = _ballot_groups(replay["events"], event=True)
    issues = []
    checked = requests = 0
    if submissions.keys() != reveals.keys():
        issues.append({"problem": "提交轮次与揭晓轮次不同"})
    for key, voters in submissions.items():
        votes = reveals.get(key, {})
        eligible = set(next(iter(voters.values()))["view"]["alive"])
        if votes.keys() != eligible or voters.keys() != eligible:
            issues.append(
                {"round": list(key), "problem": "应投席位、已投席位与已揭票席位不同"}
            )
        for seat, row in voters.items():
            if votes.get(seat, {}).get("target") != row["action"]["target"]:
                issues.append(
                    {"record_id": row["id"], "problem": "揭晓目标与密封提交不同"}
                )
    ordered = [
        (key, row) for key, group in submissions.items() for row in group.values()
    ]
    for row in replay.get("failed_attempts", []):
        if row["kind"] == "vote":
            # 失败行动没有提交；由其决策前的已公开平票事件标定处于首投或复投。
            tied = any(
                e["day"] == row["day"] and e["kind"] == "vote_tie"
                for e in (row.get("view") or {}).get("events", [])
            )
            ordered.append(((row["day"], 2 if tied else 1), row))
    for key, row in ordered:
        hidden = [e for k, votes in reveals.items() if k >= key for e in votes.values()]
        count, problems = _check_ballot_input(row, hidden, private_markers or {})
        checked += 1
        requests += count
        if problems:
            issues.append({"record_id": row["id"], "problems": problems})
    return {
        "passed": bool(submissions) and not issues,
        "vote_decisions_checked": checked,
        "vote_requests_checked": requests,
        "violations": issues,
    }


def audit_deliveries(replay: dict) -> dict:
    """从接收回执验证各席的收件箱和计票时间。LangGraph 没有这个传输层。"""
    receipts = replay.get("deliveries")
    if receipts is None:
        return {
            "available": False,
            "passed": None,
            "deliveries": 0,
            "wolf_chat_receipts": 0,
            "sealed_moderator_receipts": 0,
            "public_vote_receipts": 0,
            "violations": [],
        }
    ledger = {e["id"]: e for e in replay["events"]}
    actions = {a["id"]: a for a in replay["actions"]}
    submissions = _ballot_groups(replay["actions"])
    reveals = _ballot_groups(replay["events"], event=True)
    reveal_round = {
        e["id"]: key for key, voters in reveals.items() for e in voters.values()
    }
    wolves = {p["seat"] for p in replay["players"] if p["role"] == "wolf"}
    inbox = defaultdict(list)
    collected = defaultdict(dict)
    receivers = defaultdict(list)
    issues = []
    wolf_chat = sealed = announced = 0
    for i, msg in enumerate(receipts, 1):
        key = msg["day"], msg["ballot_round"]
        kind, target, sender = msg["message_type"], msg["recipient"], msg["sender"]
        payload = msg["payload"]
        problems = []
        if msg["sequence"] != i:
            problems.append("接收序号不连续")
        if kind in ("request_action", "observation"):
            if sender != "moderator" or not re.fullmatch(r"player:[1-9]\d*", target):
                problems.append("行动请求或观察消息的发送/接收者无效")
        elif kind in ("submit_action", "sealed_ballot"):
            if target != "moderator" or not re.fullmatch(r"player:[1-9]\d*", sender):
                problems.append("玩家提交发给了其他收件人")
        else:
            problems.append("未知消息类型")
        if kind == "observation":
            event = ledger.get(msg["event_id"])
            if not event or payload != event:
                problems.append("观察回执与裁判事件不一致")
            else:
                allowed = event["audience"]
                if allowed is not None and target not in {
                    f"player:{s}" for s in allowed
                }:
                    problems.append("私人事件投递给未授权席位")
                if event["kind"] == "wolf_chat":
                    wolf_chat += 1
                    if target not in {f"player:{s}" for s in wolves}:
                        problems.append("村民收到了狼队夜聊")
                if event["kind"] == "vote":
                    announced += 1
                    required = submissions.get(key, {})
                    if (
                        msg["phase"] != "tally"
                        or reveal_round.get(event["id"]) != key
                        or not required
                        or required.keys() != collected[key].keys()
                    ):
                        problems.append("本轮所有选票到齐前揭票，或揭票轮次错误")
                receivers[event["id"]].append(target)
                inbox[target].append(event["id"])
        elif kind == "request_action":
            if (
                set(payload) != {"alive", "legal_targets", "inbox_event_ids"}
                or payload.get("inbox_event_ids") != inbox[target]
            ):
                problems.append("请求载有额外状态或收件箱与已确认投递不同")
        elif kind == "sealed_ballot":
            sealed += 1
            record = actions.get(msg["action_id"])
            if not record or record not in submissions.get(key, {}).values():
                problems.append("密封选票缺少本轮对应的受理记录")
            else:
                seat = record["seat"]
                if (
                    msg["phase"] != "vote"
                    or sender != f"player:{seat}"
                    or record["action"]["target"] != payload.get("target")
                    or seat in collected[key]
                ):
                    problems.append("密封投票出现重复、来源或目标错误")
                collected[key][seat] = payload.get("target")
        elif kind == "submit_action" and msg["phase"] == "vote":
            problems.append("投票未经过密封提交")
        if problems:
            issues.append({"sequence": msg["sequence"], "problems": problems})
    for event_id, event in ledger.items():
        if event["kind"] not in ("vote", "wolf_chat"):
            continue
        seats = (
            submissions.get(reveal_round[event_id], {})
            if event["kind"] == "vote"
            else event["audience"] or []
        )
        if sorted(receivers[event_id]) != sorted(f"player:{s}" for s in seats):
            issues.append(
                {"event_id": event_id, "problem": "事件遗漏投递、重复或送至不合格席位"}
            )
    expected_ballots = sum(map(len, submissions.values()))
    if not wolf_chat or not announced or not sealed or sealed != expected_ballots:
        issues.append({"problem": "未完整观察到夜聊、密封提交与公开计票"})
    return {
        "available": True,
        "passed": not issues,
        "deliveries": len(receipts),
        "wolf_chat_receipts": wolf_chat,
        "sealed_moderator_receipts": sealed,
        "public_vote_receipts": announced,
        "violations": issues,
    }


def compare_rounds(directory: Path, config: dict) -> dict:
    """从两个独立首轮存档复核共同初始条件，确定性策略还须得到完全相同的公开过程。"""
    arms, replays, publics, models = {}, {}, {}, []
    for framework in ("langgraph", "autogen"):

        def read(filename: str) -> dict:
            """读取本次首轮运行生成的实际导出。"""
            return json.loads(
                (directory / framework / filename).read_text(encoding="utf-8")
            )

        replay, public, metrics, boundary = (
            read(f)
            for f in ("referee.json", "public.json", "metrics.json", "round.json")
        )
        replays[framework], publics[framework] = replay, public
        models.append(boundary["model"])
        settings_match = boundary["provider"] == config["provider"] and all(
            trace["rag_enabled"] == config["rag_enabled"]
            and trace["memory_budget"] == config["memory_budget"]
            and trace["usage"]["provider"] == config["provider"]
            and trace["usage"]["model"] == boundary["model"]
            for trace in (a["trace"] for a in replay["actions"])
        )
        counts = Counter(a["kind"] for a in replay["actions"])
        ballots = _ballot_groups(replay["actions"])
        complete = (
            boundary["day_completed"] == 1
            and replay["day"] == 2
            and replay["phase"] == "night"
            and counts["night"] == 2
            and counts["speech"] == 7
            and counts["vote"] in (7, 14)
        )
        arms[framework] = {
            "round_complete": complete,
            "model_settings_match": settings_match,
            "night_actions": counts["night"],
            "speeches": counts["speech"],
            "sealed_ballots": counts["vote"],
            "ballot_rounds": len(ballots),
            "model_requests": metrics["model_calls"],
            "total_tokens": metrics["total_tokens"],
            "privacy": audit_information_boundaries(replay, public),
            "ballot_audit": audit_ballots(replay),
            "delivery_audit": audit_deliveries(replay),
        }
    first, second = replays.values()

    def actions(replay: dict) -> list:
        """只比较已受理的行动及顺序，排除框架传输时间与成本。"""
        return [
            {k: a[k] for k in ("seat", "kind", "day", "action")}
            for a in replay["actions"]
        ]

    layout = (
        first["players"] == second["players"]
        and first["seed"] == second["seed"] == config["seed"]
    )
    rules = (
        first["mode"] == second["mode"] == "standard"
        and first["events"][0] == second["events"][0]
    )
    same_public = publics["langgraph"]["events"] == publics["autogen"]["events"]
    same_actions = actions(first) == actions(second)
    passed = (
        layout
        and rules
        and models[0] == models[1]
        and arms["autogen"]["delivery_audit"]["passed"]
        and all(
            a["round_complete"]
            and a["model_settings_match"]
            and a["privacy"]["passed"]
            and a["ballot_audit"]["passed"]
            for a in arms.values()
        )
        and (config["provider"] != "local" or (same_public and same_actions))
    )
    return {
        "name": config["name"],
        "seed": config["seed"],
        "provider": config["provider"],
        "model": models[0],
        "initial_layout_match": layout,
        "initial_rules_match": rules,
        "public_events_match": same_public,
        "accepted_actions_match": same_actions,
        "frameworks": arms,
        "passed": passed,
    }
