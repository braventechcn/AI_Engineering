"""狼人杀公开赛后工作台，通过只读 API 浏览事件、实验对照和调用用量。"""

import json
import os
from html import escape

import httpx
import streamlit as st

from src.replays import DATA_DIR, validate_game_id

API_URL = os.getenv("WEREWOLF_API_URL", "http://127.0.0.1:8540").rstrip("/")
EVENT_LABELS = {
    "game_opened": "开局",
    "dawn": "天亮",
    "speech": "发言",
    "vote": "选票",
    "vote_tie": "平票",
    "exile": "公投",
    "game_over": "终局",
}
WINNERS = {"wolves": "狼人", "villagers": "村民"}
st.set_page_config(page_title="狼人杀 · 对局回放", page_icon="🌙", layout="wide")


def request_api(path: str, *, optional: bool = False):
    """从配套服务取得公开数据，区分未生成样例和连接中断。"""
    try:
        with httpx.Client(timeout=8, trust_env=False) as client:
            response = client.get(API_URL + path)
        if optional and response.status_code == 404:
            return None
        response.raise_for_status()
        return response.json()
    except (httpx.HTTPError, ValueError):
        st.error("无法读取回放服务，请确认 API 已启动。")
        st.stop()


def render_timeline(game: dict) -> None:
    """按时间点重建当时的存活座位、发言与可见引文。"""
    days = sorted({e["day"] for e in game["events"]})
    day = st.segmented_control(
        "回合",
        days,
        format_func=lambda n: f"第 {n} 天",
        default=days[0],
        key=f"day-{game['game_id']}",
    )
    day = day or days[0]
    events = [e for e in game["events"] if e["day"] == day]
    selected = st.select_slider(
        "回放进度",
        options=[e["id"] for e in events],
        value=events[-1]["id"],
        key=f"step-{game['game_id']}-{day}",
        format_func=lambda key: key,
    )
    position = next(i for i, e in enumerate(game["events"]) if e["id"] == selected)
    prefix = game["events"][: position + 1]
    visible = {e["id"]: e for e in prefix}
    eliminated = {
        e["target"] for e in prefix if e["kind"] in {"dawn", "exile"} and e["target"]
    }
    timeline, board = st.columns([2, 1])
    with board:
        st.subheader("座位")
        seats = "".join(
            f'<div class="seat {"out" if p["seat"] in eliminated else ""}"><b>{p["seat"]:02d}</b>'
            f"<span>{'已出局' if p['seat'] in eliminated else '存活'}</span></div>"
            for p in game["players"]
        )
        st.markdown(f'<div class="seats">{seats}</div>', unsafe_allow_html=True)
        st.caption(
            f"当前 {len(game['players']) - len(eliminated)} 人存活 · 截至 {selected}"
        )
    with timeline:
        st.subheader("公开事件")
        for event in reversed([e for e in prefix if e["day"] == day]):
            actor = f" · {event['actor']} 号" if event.get("actor") else ""
            with st.container(border=True):
                st.caption(
                    f"{event['id']}  /  {EVENT_LABELS.get(event['kind'], event['kind'])}{actor}"
                )
                st.text(event["text"])
                sources = [
                    visible[key] for key in event["evidence_ids"] if key in visible
                ]
                if sources:
                    with st.expander(f"引用记录 · {len(sources)}"):
                        for item in sources:
                            st.text(f"{item['id']}  {item['text']}")


def render_evaluation(game_id: str) -> None:
    """并排显示固定场景下的原文、选票、模型发言和证据命中。"""
    report = request_api(f"/v1/games/{game_id}/evaluation", optional=True)
    if report is None:
        st.info("这局没有第二天发言的对照样例。")
        return
    st.subheader(f"第 {report['day']} 天 · {report['seat']} 号发言")
    st.write(report["question"])
    st.caption(f"{report['model']} · 每组最多 {report['memory_budget']} 个记忆字符")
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
        + {"night": "夜间讨论", "vote": "投票", "speech": "发言"}[actions[k]["kind"]],
    )
    record = actions[selected]
    move, trace, view = record["action"], record["trace"], record["view"]
    st.caption(
        f"{view['seat']} 号 · {'狼人' if view['role'] == 'wolf' else '村民'} · {view['personality']}"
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


st.markdown(
    """<style>
.seats{display:grid;grid-template-columns:1fr 1fr;gap:.6rem}
.seat{display:flex;align-items:center;justify-content:space-between;padding:.7rem 1rem;background:#e7f1fe;border:1px solid #abcaeb;border-radius:8px;color:#194d88}
.seat b{font-size:1.4rem;font-variant-numeric:tabular-nums}.seat span{font-size:.85rem}
.seat.out{background:#f0f2f5;border-color:#d3dbe4;color:#586778}
.game-header{background:#164675;color:#fff;border-radius:12px;padding:1.2rem 1.7rem;margin-bottom:1rem}
.game-header h2{color:#fff;margin:0;padding:0 0 .4rem}.game-header span{color:#dceeff}
</style>""",
    unsafe_allow_html=True,
)
st.title("狼人杀回放")
games = request_api("/v1/games")
if not games:
    st.info("暂无已完成对局。在项目目录运行 python -m cli play 生成第一局。")
    st.stop()
with st.sidebar:
    st.subheader("对局档案")
    index = {g["game_id"]: g for g in games}
    game_id = st.selectbox(
        "选择对局",
        list(index),
        format_func=lambda k: f"{'八人标准局' if index[k]['mode'] == 'standard' else '五人教学局'} · {k}",
    )
game = request_api(f"/v1/games/{game_id}/replay")
name = "八人标准局" if game["mode"] == "standard" else "五人教学局"
st.markdown(
    f'<div class="game-header"><h2>{name}</h2><span>{escape(game_id)} · {game["day"]} 天 · '
    f"{WINNERS.get(game['winner'], '未知')}阵营获胜</span></div>",
    unsafe_allow_html=True,
)
sections = ["事件回放", "RAG 对照", "成本与耗时"]
if os.getenv("WEREWOLF_REFEREE_VIEW") == "1" and st.get_option("server.address") in {
    "127.0.0.1",
    "localhost",
    "::1",
}:
    sections.append("裁判复盘")
section = st.segmented_control("工作台", sections, default="事件回放")
if section == "RAG 对照":
    render_evaluation(game_id)
elif section == "成本与耗时":
    render_cost(game_id)
elif section == "裁判复盘" and "裁判复盘" in sections:
    render_referee(game_id)
else:
    render_timeline(game)
