"""狼人杀牌桌界面。座位只使用截至所选事件已经公开的身份。"""

import base64
from html import escape
from pathlib import Path

import streamlit as st

ASSETS = Path(__file__).resolve().parents[1] / "assets"
ROLES = {
    "villager": ("🏮", "村民", "依据公开发言和票型寻找狼人。"),
    "wolf": ("🐺", "狼人", "与狼队私聊，每夜共同选择袭击目标。"),
    "seer": ("🔮", "预言家", "每夜查验一位其他存活玩家，只获知阵营。"),
    "witch": ("⚗️", "女巫", "解药和毒药各一瓶，每夜最多用一瓶，不能自救。"),
    "hunter": ("🏹", "猎人", "被狼刀或公投出局可带走一人，也可弃枪。被毒不能开枪。"),
}
PHASES = {
    "game_opened": "入夜",
    "dawn": "天亮",
    "speech": "发言",
    "vote": "揭票",
    "vote_tie": "平票",
    "exile": "放逐",
    "hunter_shot": "猎人开枪",
    "game_over": "终局",
}
ACTION_LABELS = {
    "night": "夜聊",
    "speech": "发言",
    "vote": "投票",
    "seer": "查验",
    "witch": "用药",
    "hunter": "猎人行动",
}


def theme() -> str:
    """载入牌桌样式，并将随项目分发的村庄画面嵌入背景。"""
    css = (ASSETS / "table.css").read_text(encoding="utf-8")
    artwork = ASSETS / "moon-village.jpg"
    if artwork.exists():
        encoded = base64.b64encode(artwork.read_bytes()).decode("ascii")
        css += (
            ".village-cover{background-image:linear-gradient(90deg,#07152ad9,transparent 76%),url(data:image/jpeg;base64,"
            + encoded
            + ")}"
        )
    return css


def render_header(framework: str) -> None:
    """标出当前运行的编排框架，保持两个游戏入口易于区分。"""
    st.markdown("<style>" + theme() + "</style>", unsafe_allow_html=True)
    st.markdown(
        f'<header class="village-cover"><div class="village-title"><span>{escape(framework)} · 多智能体牌桌</span>'
        "<h1>月夜狼人杀</h1></div></header>",
        unsafe_allow_html=True,
    )


def game_setup(create_game) -> None:
    """选择人数和可选身份，再由本机脚本玩家打完一局并打开回放。"""
    st.subheader("组建牌局")
    mode = st.radio(
        "玩法",
        ["standard", "teaching"],
        horizontal=True,
        format_func=lambda m: "八人标准局" if m == "standard" else "五人教学局",
    )
    selected = []
    if mode == "standard":
        selected = st.multiselect(
            "加入角色",
            ["seer", "witch", "hunter"],
            format_func=lambda r: " ".join(ROLES[r][:2]),
        )
        st.caption(
            f"2 狼人 · {6 - len(selected)} 村民"
            + "".join(f" · 1 {ROLES[r][1]}" for r in selected)
        )
    else:
        st.caption("2 狼人 · 3 村民 · 首夜平安")
    if st.button(
        "发牌开局",
        type="primary",
        width="stretch",
        help="由本地脚本玩家自动运行完整对局",
    ):
        with st.spinner("主持人正在运行牌局…"):
            result = create_game({"mode": mode, "roles": selected})
        if result:
            st.session_state["archive_pick"] = result["game_id"]
            st.rerun()


def role_guide() -> None:
    """展示支持的身份与当前桌规，手册不包含座位分配。"""
    with st.expander("身份牌与桌规"):
        for icon, label, rule in ROLES.values():
            st.markdown(f"**{icon} {label}**　{rule}")
        st.caption(
            "八人局每加入一张特殊身份牌，就替换一名普通村民。暗牌结算，平票复投一次。"
        )


def eliminated_seats(events: list[dict]) -> set[int]:
    """从此刻的公开结算还原出局席位，兼容多人同夜出局。"""
    out = set()
    for event in events:
        if event["kind"] in {"dawn", "exile", "hunter_shot"}:
            out.update(event.get("eliminated_seats", []))
            if event.get("target") is not None:
                out.add(event["target"])
    return out


def render_board(
    players: list[dict], events: list[dict], roles: dict[int, str]
) -> None:
    """显示各席存活状态；未公开的身份统一绘制为牌背。"""
    event = events[-1]
    out = eliminated_seats(events)
    active = event.get("actor")
    cards = []
    for player in players:
        seat = player["seat"]
        role = roles.get(seat, "hidden")
        icon, title = ROLES[role][:2] if role in ROLES else ("☾", "暗牌")
        status = "已出局" if seat in out else "在场"
        classes = " ".join(
            (
                "table-card",
                role if role in ROLES else "hidden",
                "out" if seat in out else "",
                "acting" if seat == active else "",
            )
        )
        cards.append(
            f'<article class="{classes}"><div class="card-seat"><b>{seat:02d}</b><span>{status}</span></div>'
            f'<span class="card-icon" aria-hidden="true">{icon}</span><strong>{title}</strong></article>'
        )
    st.markdown(
        '<section class="village-table"><div class="board-toolbar"><span>◈　议事牌桌</span>'
        f"<span>第 {event['day']} 天　/　{PHASES.get(event['kind'], '行动')}　·　{len(players) - len(out)} 人在场</span></div>"
        f'<div class="card-grid">{"".join(cards)}</div></section>',
        unsafe_allow_html=True,
    )
