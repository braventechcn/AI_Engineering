"""狼人杀牌桌，在本机发牌、主持现场对局并回看已公开的行动。"""

import json
import os

import httpx
import streamlit as st

from src.game_table import (
    ACTION_LABELS,
    PHASES,
    ROLES,
    game_setup,
    open_table,
    render_board,
    render_game_list,
    render_header,
    role_guide,
)
from src.replays import DATA_DIR, validate_game_id

API_URL = os.getenv("AUTOGEN_WEREWOLF_API_URL", "http://127.0.0.1:8550").rstrip("/")
st.set_page_config(
    page_title="AutoGen 狼人杀 · 游戏大厅", page_icon="🌙", layout="wide"
)


def request_api(path: str, *, optional: bool = False, body: dict | None = None):
    """从配套服务取得公开数据，区分未生成样例和连接中断。"""
    try:
        with httpx.Client(timeout=30, trust_env=False) as client:
            response = (
                client.get(API_URL + path)
                if body is None
                else client.post(API_URL + path, json=body)
            )
        if optional and response.status_code == 404:
            return None
        if response.status_code == 409 and path.endswith("/advance"):
            st.toast("另一张牌桌正在推进，已刷新公开进度。")
            return None
        if path.endswith("/evaluation") and response.status_code in (409, 422):
            st.info(response.json()["detail"])
            return None
        response.raise_for_status()
        return response.json()
    except (httpx.HTTPError, ValueError):
        st.error("无法连接牌桌服务或请求未完成。刷新页面可恢复已保存的进度。")
        st.stop()


def render_timeline(game: dict) -> None:
    """按时间点重建当时的存活座位、发言与可见引文。"""
    days = sorted({e["day"] for e in game["events"]})
    day_key = f"day-{game['game_id']}"
    if game["events"][-1]["kind"] == "game_over" and st.button(
        "跳到终局", key=f"end-{game['game_id']}"
    ):
        last = game["events"][-1]
        st.session_state[day_key] = last["day"]
        st.session_state[f"step-{game['game_id']}-{last['day']}"] = last["id"]
    day = st.segmented_control(
        "回合",
        days,
        format_func=lambda n: f"第 {n} 天",
        default=None if day_key in st.session_state else days[0],
        key=day_key,
    )
    day = day or days[0]
    events = [e for e in game["events"] if e["day"] == day]
    selected = events[0]["id"]
    if len(events) > 1:
        step_key = f"step-{game['game_id']}-{day}"
        selected = st.select_slider(
            "回放进度",
            options=[e["id"] for e in events],
            value=None if step_key in st.session_state else events[0]["id"],
            key=step_key,
            format_func=lambda key: key,
        )
    position = next(i for i, e in enumerate(game["events"]) if e["id"] == selected)
    prefix = game["events"][: position + 1]
    render_public_table(game, prefix, day)


def render_public_table(
    game: dict, prefix: list[dict], day: int, *, stage: str | None = None
) -> None:
    """用同一公开事件前缀绘制现场牌面或回放选中的历史画面。"""
    visible = {e["id"]: e for e in prefix}
    # 公开开枪的猎人身份从该事件起可见；完整亮牌必须到达终局事件后由用户主动开启。
    roles = {e["actor"]: "hunter" for e in prefix if e["kind"] == "hunter_shot"}
    if prefix[-1]["kind"] == "game_over":
        st.success(prefix[-1]["text"])
        if st.toggle("终局亮牌", key=f"reveal-{game['game_id']}"):
            revealed = request_api(f"/v1/games/{game['game_id']}/roles")
            roles.update(
                {player["seat"]: player["role"] for player in revealed["players"]}
            )
    board, timeline = st.columns([1.3, 1], gap="medium")
    with board:
        render_board(game["players"], prefix, roles, stage=stage)
        role_guide()
    with timeline:
        st.subheader("公开事件")
        for event in reversed([e for e in prefix if e["day"] == day]):
            actor = f" · {event['actor']} 号" if event.get("actor") else ""
            with st.container(border=True):
                st.caption(
                    f"{event['id']}  /  {PHASES.get(event['kind'], event['kind'])}{actor}"
                )
                st.text(event["text"])
                sources = [
                    visible[key] for key in event["evidence_ids"] if key in visible
                ]
                if sources:
                    with st.expander(f"引用记录 · {len(sources)}"):
                        for item in sources:
                            st.text(f"{item['id']}  {item['text']}")


def render_live_game(game: dict) -> None:
    """一次只提交本屏所见的公开游标；刷新与重新打开链接均只读取现场。"""
    game_id, phase = game["game_id"], game["phase"]
    finished = phase == "finished"
    title = "本局已结束" if finished else "现场牌桌"
    st.subheader(title)
    if finished:
        replay, evaluation = st.columns(2)
        if replay.button("回看整局"):
            open_table(game_id, view="replay")
        if evaluation.button("查看本局 RAG 对照"):
            open_table(game_id, view="rag")
    else:
        instructions = {
            "night": ("夜间行动", "执行夜间行动"),
            "speech": ("白天发言", "请下一位发言"),
            "vote": ("密封投票", "收齐选票并揭晓"),
        }
        phase_label, label = instructions.get(phase, ("主持人结算", "推进游戏"))
        if phase == "vote" and game["events"][-1]["kind"] == "vote_tie":
            label = "收齐复投并揭晓"
        if st.button(label, type="primary", key=f"advance-{game_id}-{game['cursor']}"):
            with st.spinner("主持人正在处理本次行动…"):
                request_api(
                    f"/v1/games/{game_id}/advance", body={"cursor": game["cursor"]}
                )
            st.rerun()
    st.caption(
        "本局记忆方式　"
        + (
            "开启 RAG · 按当前问题检索本席可见历史"
            if game.get("rag_enabled", True)
            else "关闭 RAG · 只取最近可见历史"
        )
    )
    stage = "终局" if finished else f"第 {game['day']} 天　/　{phase_label}"
    render_public_table(game, game["events"], game["events"][-1]["day"], stage=stage)


def render_evaluation(game_id: str) -> None:
    """并排显示固定场景下的原文、选票、模型发言和证据命中。"""
    report = request_api(f"/v1/games/{game_id}/evaluation", optional=True)
    if report is None:
        st.write(
            "用同一位村民第二天发言前的记忆、同一个问题和相同的字符预算，比较最近历史与检索。"
        )
        if not st.button("用本局生成 RAG 对照", type="primary"):
            return
        with st.spinner("正在冻结发言视图并核对两组证据…"):
            report = request_api(f"/v1/games/{game_id}/evaluation", body={})
        if report is None:
            return
    st.subheader(f"第 {report['day']} 天 · {report['seat']} 号发言")
    st.write(report["question"])
    model = "本地脚本玩家" if report["model"] == "scripted" else report["model"]
    st.caption(f"{model} · 同一局面 · 每组最多 {report['memory_budget']} 个记忆字符")
    for event in report["evidence"]:
        st.text(f"{event['id']}  {event['text']}")
    for (key, label), column in zip(
        [("recent_only", "仅最近历史"), ("rag", "启用检索")], st.columns(2), strict=True
    ):
        arm = report["arms"][key]
        with column.container(border=True):
            st.subheader(label)
            st.metric("找回标注证据", f"{arm['metrics']['gold_events_in_context']} / 2")
            st.write(arm["text"])
            with st.expander("进入本次输入的公开证据"):
                st.write(
                    "输入中的公开事件　"
                    + ("、".join(arm.get("included_public_ids", [])) or "无")
                )
                if key == "rag":
                    st.write(
                        "其中按主题检索召回　"
                        + ("、".join(arm.get("retrieved_public_ids", [])) or "无")
                    )

            st.caption(
                f"引用 {'、'.join(arm['citations']) or '无'} · 使用 {arm['memory_chars']} 个记忆字符"
            )
            st.write(
                "原话与票型归属均通过核查"
                if arm["metrics"]["supported_answer"]
                else "未通过完整证据核查"
            )


def render_cost(game_id: str) -> None:
    """从请求计量区分已知用量、估算费用和未披露的服务端 GPU 资源。"""
    metrics = request_api(f"/v1/games/{game_id}/metrics", optional=True)
    if metrics is None:
        st.info("本局尚无用量报告。")
        return
    cols = st.columns(3)
    cols[0].metric("模型请求", metrics["model_calls"])
    cols[1].metric("总 token", f"{metrics['total_tokens']:,}")
    delay = metrics["mean_latency_ms"]
    cols[2].metric(
        "单次平均响应", f"{delay / 1000:.2f} 秒" if delay is not None else "—"
    )
    rows = [
        ("输入 token", metrics["input_tokens"]),
        ("其中缓存命中", metrics["cached_input_tokens"]),
        ("输出 token", metrics["output_tokens"]),
        ("请求失败数", metrics["failed_requests"]),
        ("未报告用量的请求数", metrics["calls_missing_usage"]),
        ("累计模型响应时间", f"{metrics['observed_request_seconds']} 秒"),
        (
            "P95 响应",
            f"{metrics['p95_latency_ms']} 毫秒"
            if metrics["p95_latency_ms"] is not None
            else "—",
        ),
        (
            "估算费用（人民币）",
            metrics["estimated_cost_cny"]
            if metrics["estimated_cost_cny"] is not None
            else "—",
        ),
    ]
    st.markdown(
        "| 计量 | 值 |\n|---|---:|\n"
        + "\n".join(f"| {name} | {value} |" for name, value in rows)
    )
    for model, count in metrics["provider_calls"].items():
        st.caption(f"{model} · {count} 次请求")
    st.caption(metrics["gpu"]["note"])


def render_comparisons() -> None:
    """展示同一首轮在两种框架上的行动、投递与信息隔离结果。"""
    reports = request_api("/v1/comparisons")
    if not reports:
        st.info("运行 python -m compare 生成首轮对照。")
        return
    by_name = {report["name"]: report for report in reports}
    name = st.selectbox("对照记录", list(by_name))
    report = by_name[name]
    st.subheader("首轮通信与调度")
    st.caption(
        f"{report['model'] or report['provider']} · 八人标准局 · 截至首日计票结束"
    )
    for field, label in (
        ("initial_layout_match", "身份与性格"),
        ("initial_rules_match", "开局规则"),
        ("accepted_actions_match", "玩家行动"),
        ("public_events_match", "公开事件"),
    ):
        st.write(f"{label}　{'一致' if report[field] else '有差异'}")
    for column, (key, label) in zip(
        st.columns(2),
        (("langgraph", "LangGraph"), ("autogen", "AutoGen Core")),
        strict=True,
    ):
        data = report["frameworks"][key]
        with column.container(border=True):
            st.subheader(label)
            st.write(
                f"夜间行动 {data['night_actions']} · 发言 {data['speeches']} · 密封选票 {data['sealed_ballots']}"
            )
            st.write(
                f"计票轮数 {data['ballot_rounds']} · 模型请求 {data['model_requests']}"
            )
            if data["deliveries"] is not None:
                st.write(f"接收端确认 {data['deliveries']} 条投递")
            for field, text in (
                ("wolf_privacy_passed", "村民夜聊隔离"),
                ("ballot_privacy_passed", "揭票前隔离"),
            ):
                st.write(f"{text}　{'通过' if data[field] else '未通过'}")


def render_referee(game_id: str) -> None:
    """在显式启用的本机工作台查看终局存档中的单步观察、策略依据和实际动作。"""
    path = DATA_DIR / "replays" / validate_game_id(game_id) / "referee.json"
    replay = json.loads(path.read_text(encoding="utf-8"))
    if replay["phase"] != "finished":
        st.info("裁判复盘在对局结束后开放。")
        return
    actions = {a["id"]: a for a in replay["actions"]}
    selected = st.selectbox(
        "选择裁判记录",
        list(actions),
        format_func=lambda k: f"{k} · 第 {actions[k]['day']} 天 · {actions[k]['seat']} 号 · "
        + ACTION_LABELS[actions[k]["kind"]],
    )
    record = actions[selected]
    move, trace, view = record["action"], record["trace"], record["view"]
    st.caption(
        f"{view['seat']} 号 · {ROLES[view['role']][0]} {ROLES[view['role']][1]} · {view['personality']}"
    )
    st.subheader("当时的观察")
    included = set(trace["included_event_ids"])
    for event in view["events"]:
        if event["id"] in included:
            st.text(f"{event['id']}  {event['text']}")
    st.subheader("行动依据与结果")
    st.text(move["reason"] or "未提供简述")
    if move["text"]:
        st.text(move["text"])
    if move["target"] is not None:
        st.write(f"选择 {move['target']} 号")
    with st.expander("实际模型输入与调用计量"):
        st.json({"messages": trace["messages"], "calls": trace["calls"]})
    with st.expander("AutoGen 收发回执"):
        st.json([r for r in replay["deliveries"] if r["action_id"] == selected])


render_header("AutoGen Core")
game_id = st.query_params.get("game")
if not game_id:
    section = st.segmented_control(
        "游戏大厅",
        ["新游戏", "继续对局", "历史回放"],
        default=None if "lobby_section" in st.session_state else "新游戏",
        key="lobby_section",
    )
    if section == "历史回放":
        render_game_list(request_api("/v1/games"), replay=True)
    elif section == "继续对局":
        render_game_list(request_api("/v1/games/live"), replay=False)
    else:
        game_setup(lambda settings: request_api("/v1/games", body=settings))
        role_guide()
    st.stop()

back, restart = st.columns(2)
if back.button("切换对局"):
    st.query_params.clear()
    st.session_state["lobby_section"] = "继续对局"
    st.rerun()
if restart.button("新开一局", type="primary"):
    open_table()
try:
    validate_game_id(game_id)
except ValueError:
    st.error("对局链接无效。请返回游戏大厅选择牌局。")
    st.stop()

if st.query_params.get("view") not in ("replay", "rag"):
    live = request_api(f"/v1/games/{game_id}/state", optional=True)
    if live is not None:
        render_live_game(live)
        st.stop()
game = request_api(f"/v1/games/{game_id}/replay", optional=True)
if game is None:
    st.info("找不到这份回放。可以在游戏大厅继续尚未结束的对局。")
    st.stop()
st.subheader("历史回放")
sections = ["事件回放", "框架对照", "RAG 对照", "成本与耗时"]
if os.getenv("AUTOGEN_WEREWOLF_REFEREE_VIEW") == "1" and st.get_option(
    "server.address"
) in {
    "127.0.0.1",
    "localhost",
    "::1",
}:
    sections.append("裁判复盘")
section = st.segmented_control(
    "工作台",
    sections,
    default="RAG 对照" if st.query_params.get("view") == "rag" else "事件回放",
    key=f"archive_panel_{game_id}",
)
if section == "RAG 对照":
    render_evaluation(game_id)
elif section == "框架对照":
    render_comparisons()
elif section == "成本与耗时":
    render_cost(game_id)
elif section == "裁判复盘" and "裁判复盘" in sections:
    render_referee(game_id)
else:
    render_timeline(game)
