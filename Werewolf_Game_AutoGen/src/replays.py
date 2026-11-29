"""读写赛后回放，提供面向观众的公开事件和不含玩家私聊的用量统计。"""

import json
import math
import os
import re
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "werewolf_game_autogen"


def validate_game_id(game_id: str) -> str:
    """限定存档名称，避免从指定数据根目录之外读取文件。"""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", game_id):
        raise ValueError("对局编号只接受字母、数字、下划线和短横线")
    return game_id


def write_json(path: Path, record: dict) -> None:
    """原子替换 JSON 文件，避免读者在刷新页面时读到尚未写完的内容。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        "w", dir=path.parent, encoding="utf-8", delete=False
    ) as output:
        pending = Path(output.name)
        try:
            json.dump(record, output, ensure_ascii=False, indent=2, allow_nan=False)
            output.write("\n")
        except BaseException:
            pending.unlink(missing_ok=True)
            raise
    try:
        os.replace(pending, path)
    finally:
        pending.unlink(missing_ok=True)


def read_public_replay(data_dir: Path, game_id: str) -> dict:
    """只打开公开导出，并检查事件受众，防止误把裁判存档作为公开回放。"""
    path = data_dir / "replays" / validate_game_id(game_id) / "public.json"
    replay = json.loads(path.read_text(encoding="utf-8"))
    if (
        replay.get("game_id") != game_id
        or replay.get("visibility") != "public"
        or any(e["audience"] is not None for e in replay["events"])
    ):
        raise ValueError("回放的受众与公开发布范围不一致")
    public_fields = {
        "schema_version",
        "game_id",
        "mode",
        "day",
        "phase",
        "winner",
        "alive",
        "visibility",
        "players",
        "events",
    }
    event_fields = {
        "id",
        "day",
        "phase",
        "kind",
        "text",
        "actor",
        "target",
        "audience",
        "evidence_ids",
    }
    if set(replay) != public_fields or any(
        set(p) != {"seat", "personality"} for p in replay["players"]
    ):
        raise ValueError("公开存档与观众视图格式不符")
    seats = {p["seat"] for p in replay["players"]}
    for event in replay["events"]:
        if set(event) == event_fields:
            continue
        if event.get("kind") != "dawn" or set(event) != event_fields | {
            "eliminated_seats"
        }:
            raise ValueError("公开事件存在未知字段")
        out = event["eliminated_seats"]
        if (
            not isinstance(out, list)
            or any(type(seat) is not int or seat not in seats for seat in out)
            or len(set(out)) != len(out)
        ):
            raise ValueError("清晨的出局名单包含无效或重复席位")
    return replay


def read_public_comparison(data_dir: Path, name: str) -> dict:
    """从双框架裁判报告中投影可公开的计数与布尔检查结果。"""
    path = data_dir / "comparisons" / validate_game_id(name) / "comparison.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    summaries = {}
    for framework in ("langgraph", "autogen"):
        run = report["frameworks"][framework]
        summaries[framework] = {
            key: run[key]
            for key in (
                "night_actions",
                "speeches",
                "sealed_ballots",
                "ballot_rounds",
                "model_requests",
            )
        }
        summaries[framework].update(
            wolf_privacy_passed=run["privacy"]["passed"],
            ballot_privacy_passed=run["ballot_audit"]["passed"],
            deliveries=run["delivery_audit"]["deliveries"]
            if run["delivery_audit"]["available"]
            else None,
        )
    return {
        "name": name,
        "provider": report["provider"],
        "model": report["model"],
        "initial_layout_match": report["initial_layout_match"],
        "initial_rules_match": report["initial_rules_match"],
        "public_events_match": report["public_events_match"],
        "accepted_actions_match": report["accepted_actions_match"],
        "frameworks": summaries,
    }


def summarize_usage(
    replay: dict, rates: tuple[float, float, float] | None = None
) -> dict:
    """汇总实际调用。缺失用量单列，估价按缓存命中、未命中输入和输出分别计算。"""
    totals = Counter()
    providers = Counter()
    by_kind = Counter()
    latencies = []
    actions = replay["actions"]
    calls = [call for action in actions for call in action["trace"]["calls"]]
    calls.extend(replay.get("failed_calls", []))
    missing_usage = missing_cache = 0
    for call in calls:
        providers[f"{call['provider']}/{call['model']}"] += 1
        if call.get("latency_ms") is not None:
            latencies.append(call["latency_ms"])
        if call.get("prompt_tokens") is None or call.get("completion_tokens") is None:
            missing_usage += 1
            continue
        totals["input"] += call["prompt_tokens"]
        totals["output"] += call["completion_tokens"]
        if call.get("cached_tokens") is None:
            missing_cache += 1
        else:
            totals["cache"] += call["cached_tokens"]
    by_kind.update(action["kind"] for action in actions)
    latencies.sort()
    price = None
    if rates is not None:
        if not all(math.isfinite(x) and x >= 0 for x in rates):
            raise ValueError("单价必须是非负有限数")
        if len(providers) > 1:
            raise ValueError("多个模型的费用须分别使用各自单价")
        if calls and not missing_usage and (not missing_cache or rates[0] == rates[1]):
            hit, miss, output = rates
            price = round(
                (
                    totals["cache"] * hit
                    + (totals["input"] - totals["cache"]) * miss
                    + totals["output"] * output
                )
                / 1_000_000,
                6,
            )
    return {
        "game_id": replay["game_id"],
        "decisions": len(actions),
        "by_action": dict(by_kind),
        "provider_calls": dict(providers),
        "model_calls": len(calls),
        "failed_requests": sum(not call["success"] for call in calls),
        "calls_missing_usage": missing_usage,
        "calls_missing_cache_count": missing_cache,
        "input_tokens": totals["input"],
        "output_tokens": totals["output"],
        "cached_input_tokens": totals["cache"],
        "total_tokens": totals["input"] + totals["output"],
        "mean_latency_ms": round(sum(latencies) / len(latencies), 1)
        if latencies
        else None,
        "p95_latency_ms": round(latencies[math.ceil(len(latencies) * 0.95) - 1], 1)
        if latencies
        else None,
        "observed_request_seconds": round(sum(latencies) / 1000, 2),
        "cny_per_million_tokens_hit_miss_output": list(rates)
        if rates is not None
        else None,
        "estimated_cost_cny": price,
        "gpu": {
            "client_inference_gpu_count": 0,
            "provider_gpu_seconds": None,
            "note": "脚本玩家和检索使用 CPU。远端 API 未报告推理 GPU 型号、显存或占用时长。",
        },
        "public_events": sum(e["audience"] is None for e in replay["events"]),
        "all_events": len(replay["events"]),
    }
