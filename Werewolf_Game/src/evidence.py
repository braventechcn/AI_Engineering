"""按公开发言和已揭晓选票展示该局真实决策使用的发言证据。"""

import json
from collections import defaultdict
from pathlib import Path

from .memory import render_event
from .replays import validate_game_id
from .schemas import GameEvent


def _public_ids(recorded: list | None, available: set[str]) -> list[str] | None:
    """保留记录顺序；区分旧档未记录与已记录的空结果。"""
    if not isinstance(recorded, list) or not all(isinstance(i, str) for i in recorded):
        return None
    return list(dict.fromkeys(i for i in recorded if i in available))


def _model_history(trace: dict, call: dict) -> str | None:
    """从成功请求对应的消息前缀取出 history，不把纠错消息或整段提示发到前端。"""
    messages = trace.get("messages")
    count = call.get("input_message_count")
    if (
        not isinstance(messages, list)
        or type(count) is not int
        or not 2 <= count <= len(messages)
    ):
        return None
    message = messages[1]
    if message.get("role") != "user":
        return None
    try:
        payload = json.loads(message["content"])
    except (KeyError, TypeError, ValueError):
        return None
    return payload.get("history") if isinstance(payload, dict) else None


def _input_evidence(
    trace: dict, eligible: set[str], view_events: list | None
) -> tuple[str | None, str | None, str | None, list | None]:
    """核对脚本的实际选段或远端成功请求的历史正文，仅暴露以前公开的发言编号。"""
    usage = trace.get("usage") or {}
    provider, model = usage.get("provider"), usage.get("model")
    calls = trace.get("calls")
    selected_ids = trace.get("included_event_ids")
    selected = (
        _public_ids(selected_ids, eligible) if isinstance(view_events, list) else None
    )
    if calls == [] and provider == "local":
        return (
            provider,
            model,
            "local_context" if selected is not None else None,
            selected,
        )
    if not calls or calls[-1].get("success") is not True:
        return provider, model, None, None
    call = calls[-1]
    provider, model = call.get("provider"), call.get("model")
    history = _model_history(trace, call)
    if not isinstance(history, str) or selected is None:
        return provider, model, None, None
    budget = trace.get("memory_budget")
    by_id = {e["id"]: e for e in view_events}
    lines = []
    for key in selected_ids:
        if key not in by_id:
            return provider, model, None, None
        line = render_event(GameEvent.model_validate(by_id[key]))
        if type(budget) is int and len(line) > budget:
            line = line[: budget - 1] + "…"
        lines.append(line)
    # 比较完整正文，避免把发言中提到的 ID 或没有随成功请求发出的选段计作输入。
    if history != "\n".join(lines):
        return provider, model, None, None
    return provider, model, "model_request", selected


def _accepted_actions(referee: dict, public_moves: list[dict]) -> dict:
    """按日、动作、席位及出现次数匹配公开结果；复投时检查每次实际目标。"""
    actions = defaultdict(list)
    events = defaultdict(list)
    for record in referee.get("actions", []):
        if record["kind"] in ("speech", "vote"):
            actions[record["day"], record["kind"], record["seat"]].append(record)
    for event in public_moves:
        events[event["day"], event["kind"], event["actor"]].append(event)
    matched = {}
    for key, group in events.items():
        decisions = actions[key]
        if len(decisions) != len(group):
            continue
        for record, event in zip(decisions, group, strict=True):
            field = "text" if event["kind"] == "speech" else "target"
            if record["action"].get(field) == event[field]:
                matched[event["id"]] = record
    return matched


def read_game_evidence(data_dir: Path, public: dict) -> dict:
    """读取同一终局的裁判记录，投影公开动作的原始检索、输入与最终引用。"""
    game_id = validate_game_id(public["game_id"])
    if (
        public.get("phase") != "finished"
        or public.get("winner") not in ("wolves", "villagers")
        or not public["events"]
        or public["events"][-1]["kind"] != "game_over"
    ):
        raise ValueError("证据记录仅对已公布终局的对局开放")
    path = data_dir / "replays" / game_id / "referee.json"
    referee = json.loads(path.read_text(encoding="utf-8"))
    if (
        referee.get("visibility") != "referee"
        or public.get("visibility") != "public"
        or any(
            referee.get(key) != public.get(key)
            for key in ("game_id", "mode", "phase", "day", "winner")
        )
        or [e for e in referee["events"] if e["audience"] is None] != public["events"]
    ):
        raise ValueError("公开回放与裁判记录不匹配")

    moves = [e for e in public["events"] if e["kind"] in ("speech", "vote")]
    matched = _accepted_actions(referee, moves)
    previous = {}
    speeches = {}
    actions = []
    for event in moves:
        record = matched.get(event["id"], {})
        trace = record.get("trace") or {}
        view = record.get("view") or {}
        view_events = view.get("events")
        if (
            view.get("game_id"),
            view.get("day"),
            view.get("seat"),
            view.get("phase"),
        ) != (game_id, event["day"], event["actor"], event["kind"]):
            view_events = None
        eligible = {
            e["id"]
            for e in (view_events or [])
            if e["id"] in previous and e == previous[e["id"]]
        }
        provider, model, source, included = _input_evidence(
            trace, eligible, view_events
        )
        recorded_citations = record.get("action", {}).get("evidence_ids")
        # 发言以最终公开的引用为准；选票所附出处来自主持人接受的动作，而非模型草稿。
        if event["kind"] == "speech":
            recorded_citations = event.get("evidence_ids")
        citations = _public_ids(
            recorded_citations,
            eligible if isinstance(view_events, list) else set(previous),
        )
        actions.append(
            {
                "action_id": record.get("id"),
                "event_id": event["id"],
                "day": event["day"],
                "seat": event["actor"],
                "kind": event["kind"],
                "text": event["text"],
                "rag_enabled": trace.get("rag_enabled"),
                "provider": provider,
                "model": model,
                "input_source": source,
                "retrieved_ids": _public_ids(trace.get("retrieved_event_ids"), eligible)
                if isinstance(view_events, list)
                else None,
                "included_ids": included,
                "cited_ids": citations,
            }
        )
        if event["kind"] == "speech":
            previous[event["id"]] = event
            speeches[event["id"]] = {
                "id": event["id"],
                "day": event["day"],
                "seat": event["actor"],
                "text": event["text"],
            }
    return {"game_id": game_id, "speeches": speeches, "actions": actions}
