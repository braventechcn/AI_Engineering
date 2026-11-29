"""蓝色 GraphRAG 工作台，支持离线复查配对实验和实时双路查询。"""

import os
from html import escape
from pathlib import Path


import streamlit as st

from src import ui

ROOT = Path(__file__).resolve().parent

REPORT = ROOT / "reports" / "comparison.json"
API = os.getenv("GRAPH_RAG_API_URL", "http://127.0.0.1:8519").rstrip("/")
DEFAULT_QUESTION = (
    "What is the nickname of the city where Darling's Waterfront Pavilion is located?"
)
METHODS = {"hybrid": "混合检索", "graph": "混合检索 + 图扩展"}


def render_paths(paths):
    """
    展示每次扩展的起点、目标、关系方向与原句

    Params:
        paths: 图组为本题产生的遍历路径
    """
    if not paths:
        st.info("本题没有可用的邻居扩展，图组沿用混合检索排名。")
        return
    for path in paths:
        edge = path["edge"]
        seed = escape(path["seed_source"].removesuffix(".md"))
        src, dst = (escape(edge[k].removesuffix(".md")) for k in ("source", "target"))
        direction = "正向" if path["seed_source"] == edge["source"] else "反向"
        st.html(
            f'<div class="gr-path"><small>起点 · {seed}　{direction}遍历</small>'
            f'<div class="gr-nodes"><span class="gr-node">{src}</span>'
            f'<span class="gr-edge">── {escape(edge["predicate"])} →</span>'
            f'<span class="gr-node">{dst}</span></div>'
            f"<p>{escape(edge['quote'])}</p></div>"
        )


def show_outputs(outputs):
    """
    并排显示混合组、图组的答案及实际送入模型的证据

    Params:
        outputs: query 返回的 hybrid、graph 两组记录
    """
    cols = st.columns(2)
    for col, (mode, label) in zip(cols, METHODS.items(), strict=True):
        row = outputs[mode]
        gen = row["generation"]
        citations = "、".join(f"[{i}]" for i in gen["citations"]) or "无"
        reply = escape(gen["answer"])
        with col:
            st.html(
                f'<div class="gr-answer {mode}"><small>{label}</small><strong>{reply}</strong>'
                f"<p>模型引用 {citations}　·　{row['tokens']} tokens</p></div>"
            )
            if "score" in row:
                score = row["score"]
                st.caption(
                    f"证据覆盖 {'完整' if score['all_facts'] else '不完整'}　·　答案 {'精确匹配' if score['em'] else '未精确匹配'}"
                )
            with st.expander(f"{label}的 {len(row['evidence'])} 个片段"):
                for i, block in enumerate(row["evidence"], 1):
                    st.write(
                        f"[{i}] {block['title']}"
                        + ("　· 已引用" if i in gen["citations"] else "")
                    )
                    st.text(block["text"])
    st.subheader("图扩展路径")
    render_paths(outputs["graph"]["paths"])
    with st.expander("查看原始混合排名"):
        st.table(
            [
                {
                    "名次": i,
                    "条目": h["title"],
                    "向量排名": h["routes"].get("vector", {}).get("rank"),
                    "BM25 排名": h["routes"].get("bm25", {}).get("rank"),
                }
                for i, h in enumerate(outputs["hybrid"]["candidate_pool"], 1)
            ]
        )


def review(rows):
    """
    按图扩展前后是否找齐标注句筛题，并复查逐题证据

    Params:
        rows: 评估报告中的逐题记录
    """
    filters = ["全部问题", "图扩展补齐", "图扩展丢失", "两组均未找齐"]
    selected = st.pills("筛选证据变化", filters, default=filters[0], required=True)
    filtered = []
    for case in rows:
        a, b = (case["outputs"][k]["score"]["all_facts"] for k in METHODS)
        category = (
            "图扩展补齐"
            if b and not a
            else "图扩展丢失"
            if a and not b
            else "两组均未找齐"
            if not a
            else None
        )
        if selected == filters[0] or category == selected:
            filtered.append(case)
    if not filtered:
        st.info("此条件下没有题目。")
        return
    default = next(
        (i for i, r in enumerate(filtered) if r["question"] == DEFAULT_QUESTION), 0
    )
    lookup = {case["id"]: case for case in filtered}
    chosen = st.selectbox(
        f"选择问题（{len(filtered)} 道）",
        list(lookup),
        index=default,
        format_func=lambda key: lookup[key]["question"],
        key=f"question-{selected}",
    )
    case = lookup[chosen]
    st.html(
        f'<div class="gr-card"><small>HotpotQA 原题</small><strong>{escape(case["question"])}</strong>'
        f"<p>参考答案　{escape(case['answer'])}</p></div>"
    )
    show_outputs(case["outputs"])
    with st.expander("核对人工标注的支持句"):
        for f in case["supporting_facts"]:
            st.write(f"{f['title']} · 句子下标 {f['sentence_index']}")
            st.text(f["text"])


def summary(report):
    """
    展示全部题目或新增题目的指标，并列出产生这些结果的模型与预算

    Params:
        report: 含 summary、new_only、settings 和 rows 的评估报告
    """
    group = st.radio("评估范围", ["全部问题", "仅新增问题"], horizontal=True)
    results = report["summary"] if group == "全部问题" else report["new_only"]
    count = len(report["rows"]) if group == "全部问题" else report["group_sizes"]["new"]
    st.caption(f"配对评估共 {count} 道题。两组使用相同的原题、生成模型与片段预算。")
    metrics = [
        ("all_facts", "找齐全部标注原句"),
        ("em", "答案精确匹配"),
        ("f1", "答案词级 F1"),
        ("fact_recall", "标注原句召回率"),
        ("cited_all", "引用覆盖全部标注原句"),
        ("grounded_em", "精确答对且证据完整"),
    ]
    cols = st.columns(3)
    for i, (key, label) in enumerate(metrics):
        bars = ""
        for mode, name in METHODS.items():
            value = results[mode][key] * 100
            bars += f'<div class="gr-label"><span>{name}</span><b>{value:.1f}%</b></div><div class="gr-bar {mode}"><i style="width:{value:.3f}%"></i></div>'
        with cols[i % 3]:
            st.html(f'<div class="gr-metric"><strong>{label}</strong>{bars}</div>')
    st.subheader("运行设置")
    s = report["settings"]
    st.write(
        f"向量模型 {s['embedding']['model']}　·　回答模型 {s['generator']['model']}　·　融合候选 {s['candidate_k']}　·　最终片段 {s['top_k']}　·　上下文上限 {s['context_budget']} tokens"
    )


def live():
    """向查询接口发送自定义问题，保留最近一次成功的双组结果"""
    state = ui.status(API)
    if state is None:
        return
    question = st.text_area("输入英文问题", value=DEFAULT_QUESTION, height=85)
    submit, refresh = st.columns([2, 1])
    run = submit.button(
        "运行双路查询",
        type="primary",
        disabled=not question.strip() or not state["serving"],
    )
    refresh.button("刷新知识库状态")
    if run:
        with st.spinner("正在检索、沿图查找证据并生成两组回答…"):
            result = ui.request(
                API,
                "POST",
                "/v1/queries",
                json={"question": question.strip()},
                timeout=180,
            )
            if result is not None:
                st.session_state.live_result = result
    if "live_result" in st.session_state:
        result = st.session_state.live_result
        st.write(f"查询结果 · {result['question']}")
        st.caption(f"查询版本 {result['revision']}")
        show_outputs(result["outputs"])


ui.setup("GraphRAG 检索工作台", ":material/hub:")
report = ui.saved_report(API, REPORT.parent, (REPORT.name,), select=False)
stats = (
    [
        (len(report["rows"]), "评估问题"),
        (report["settings"]["entities"], "知识条目"),
        (report["settings"]["edges"], "关系记录"),
    ]
    if report
    else []
)
ui.header("GraphRAG 检索工作台", "HotpotQA · 多跳问答与证据对照", stats)
tabs = (["逐题对照", "评估总览"] if report else []) + ["实时提问", "知识库管理"]
page = ui.navigation(tabs)
if page == "逐题对照":
    review(report["rows"])
elif page == "评估总览":
    summary(report)
elif page == "实时提问":
    live()
else:
    ui.knowledge_base(API)
