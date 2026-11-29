"""狼人杀牌桌界面。座位只使用截至所选事件已经公开的身份。"""

import base64
from datetime import datetime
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


def open_table(game_id: str | None = None, *, view: str | None = None) -> None:
    """让当前牌局可通过浏览器地址恢复；无编号时回到新游戏大厅。"""
    if game_id is None:
        st.query_params.clear()
        st.session_state["lobby_section"] = "新游戏"
    else:
        params = {"game": game_id}
        if view:
            params["view"] = view
        st.query_params.from_dict(params)
    st.rerun()


def player_model_name(provider: str | None, model: str | None) -> str:
    """显示本局实际选择的渠道和型号，也能标识缺少模型记录的旧局。"""
    if provider == "local" or model == "scripted":
        return "本地脚本"
    channel = {"glm": "GLM", "deepseek": "DeepSeek"}.get(provider)
    if channel and model:
        return f"{channel} · {model}"
    return model or channel or "型号未记录"


def game_setup(create_game, models: list[dict]) -> None:
    """选择阵容并发牌，等主持人推进后才开始处理夜间行动。"""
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
    catalogue = {item["provider"]: item for item in models}
    providers = [key for key in ("glm", "deepseek", "local") if key in catalogue]
    ready = next(key for key in providers if catalogue[key]["available"])
    provider = st.radio(
        "玩家模型",
        providers,
        index=providers.index(ready),
        horizontal=True,
        format_func=lambda key: player_model_name(key, catalogue[key]["model"]),
        help="所选模型驱动本局全部座位。凭据由后端读取。",
    )
    available = catalogue[provider]["available"]
    if not available:
        st.info(
            f"要使用该渠道，请在仓库根目录 .env 中配置 {provider.upper()}_API_KEY。"
        )
    rag_enabled = st.toggle(
        "启用 RAG 记忆检索",
        value=True,
        help="开启时按当前问题召回本席可见的发言与票型。关闭时只读取最近历史。",
    )
    if st.button("开始新游戏", type="primary", disabled=not available):
        with st.spinner("正在洗牌、分配座位…"):
            game = create_game(
                {
                    "mode": mode,
                    "roles": selected,
                    "rag_enabled": rag_enabled,
                    "provider": provider,
                }
            )
        if game is not None:
            open_table(game["game_id"])
    st.caption("发牌后停在第一夜。你推进游戏时，所选玩家才开始行动。")


def render_game_list(games: list[dict], *, replay: bool) -> None:
    """按阵容、玩家模型和时间列出牌局，编号仅用于打开对应记录。"""
    if not games:
        st.info("暂无历史回放。" if replay else "暂无进行中的对局。")
        return
    for game in games:
        eight = game["mode"] == "standard"
        roster = "、".join(ROLES[role][1] for role in game["special_roles"])
        title = f"八人局 · {roster or '两狼六民'}" if eight else "五人教学局 · 两狼三民"
        timestamp = game.get("saved_at" if replay else "created_at")
        subtitle = []
        model = game.get("player_model")
        if model:
            subtitle.append("本地脚本" if model == "scripted" else model)
        if timestamp:
            moment = datetime.fromisoformat(
                timestamp.replace("Z", "+00:00")
            ).astimezone()
            subtitle.append(
                moment.strftime("%Y-%m-%d %H:%M:%S") + (" 归档" if replay else " 开局")
            )
        subtitle.append(f"第 {game['day']} 天")
        if replay:
            subtitle.append(
                {"villagers": "好人获胜", "wolves": "狼人获胜"}.get(
                    game.get("winner"), "阶段回放"
                )
            )
        with st.container(border=True):
            info, action = st.columns([3, 1], vertical_alignment="center")
            info.markdown(f"**{title}**")
            info.caption("　·　".join(subtitle))
            if action.button(
                "打开回放" if replay else "回到牌桌", key=f"open-{game['game_id']}"
            ):
                open_table(game["game_id"], view="replay" if replay else None)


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
    players: list[dict],
    events: list[dict],
    roles: dict[int, str],
    *,
    stage: str | None = None,
) -> None:
    """显示各席存活状态；未公开的身份统一绘制为牌背。"""
    event = events[-1]
    out = eliminated_seats(events)
    active = event.get("actor")
    heading = stage or f"第 {event['day']} 天　/　{PHASES.get(event['kind'], '行动')}"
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
        f"<span>{escape(heading)}　·　{len(players) - len(out)} 人在场</span></div>"
        f'<div class="card-grid">{"".join(cards)}</div></section>',
        unsafe_allow_html=True,
    )
