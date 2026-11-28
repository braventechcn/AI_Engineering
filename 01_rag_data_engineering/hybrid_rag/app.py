"""HybridRAG 文档问答工作台，在线操作均使用实验的 REST 接口。"""

import os
from pathlib import Path
import sys

import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT.parent) not in sys.path:
    sys.path.insert(0, str(ROOT.parent))
from rag_shared import ui  # noqa: E402 (Streamlit script entry point)

API = os.getenv("HYBRID_RAG_API_URL", "http://127.0.0.1:8516").rstrip("/")
MODES = {
    "vector": "向量",
    "bm25": "BM25",
    "hybrid": "混合检索",
    "vector_rerank": "向量 + Rerank",
    "hybrid_rerank": "混合检索 + Rerank",
}


def retrieval_options(evaluation=False):
    """收集两种操作共用的候选、上下文预算及回答模型配置。"""
    candidates = st.number_input("每路候选数", 1, 100, 20)
    top = st.number_input("最终片段数", 1, candidates, min(5, candidates))
    generate = st.checkbox(
        "为每种方式生成回答" if evaluation else "生成带引用的回答", value=not evaluation
    )
    budget = st.number_input(
        "证据预算（tokens）", 64, 16384, 4096, disabled=not generate
    )
    provider = st.selectbox(
        "回答模型渠道",
        ["dashscope", "openai", "glm", "deepseek"],
        disabled=not generate,
    )
    return dict(
        candidate_k=candidates,
        top_k=top,
        context_budget=budget,
        generate=generate,
        llm_provider=provider,
    )


def query_page():
    """对照检索通道、重排前后的名次和实际送入回答模型的片段。"""
    mode = st.selectbox("检索方式", list(MODES), index=2, format_func=MODES.get)
    with st.expander("检索与回答设置"):
        options = retrieval_options()
    question = st.text_area(
        "问题", placeholder="TXT 文件在文档摘要问答和文档助理中的大小限制一样吗？"
    )
    if st.button("查询知识库", type="primary", disabled=not question.strip()):
        with st.spinner("正在检索知识库…"):
            result = ui.request(
                API,
                "POST",
                "/v1/queries",
                json=dict(question=question, mode=mode, **options),
                timeout=180,
            )
            if result:
                st.session_state.last_query = result
    if "last_query" not in st.session_state:
        return
    row = st.session_state.last_query
    result = row["outputs"]
    st.write(row["question"])
    st.caption(f"{MODES[result['mode']]}　·　版本 {row['revision']}")
    generation = result.get("generation")
    if generation:
        st.subheader(
            {"answered": "回答", "insufficient": "资料不足", "clarify": "需要澄清"}[
                generation["status"]
            ]
        )
        st.write(generation["answer"])
    st.subheader("回答所用证据" if generation else "检索片段")
    for i, hit in enumerate(
        generation["evidence"] if generation else result["hits"], 1
    ):
        m = hit["metadata"]
        with st.expander(f"[{i}] {m['source']} · {m['locator']}"):
            st.text(hit["text"])
            st.json(hit["routes"])


def manage():
    """共用文档导入，另提供切分预览与向量索引配置。"""
    state = ui.knowledge_base(API)
    if state is None:
        return
    spec = state["index_settings"]
    st.subheader("解析与建库")
    size = st.number_input("片段上限（tokens）", 128, 2048, spec.get("chunk_size", 512))
    overlap = st.number_input(
        "相邻片段重叠（tokens）",
        0,
        size // 2 - 1,
        min(spec.get("overlap", 64), size // 2 - 1),
    )
    channels = ["dashscope", "openai", "glm"]
    provider = spec.get("embedding", {}).get("provider", "dashscope")
    embedding = st.selectbox("向量模型渠道", channels, index=channels.index(provider))
    options = dict(chunk_size=size, overlap=overlap)
    if st.button("预览解析结果"):
        preview = ui.request(
            API, "POST", "/v1/knowledge-base/inspection", json=options, timeout=120
        )
        if preview:
            st.json(preview["summary"])
            st.dataframe(
                [
                    {
                        "来源": n["metadata"]["source"],
                        "位置": n["metadata"]["locator"],
                        "片段": n["text"],
                    }
                    for n in preview["nodes"]
                ],
                hide_index=True,
            )
    rebuild = st.checkbox("重新计算全部向量（更改切分或模型时使用）")
    if st.button("应用索引设置", type="primary"):
        if ui.request(
            API,
            "PUT",
            "/v1/knowledge-base/index-settings",
            json=dict(**options, embedding_provider=embedding, rebuild=rebuild),
        ):
            st.success("已安排建库，知识库状态将显示新版本。")


def evaluations():
    """运行固定评估并复查归档中的问题、回答和命中记录。"""
    selected = st.multiselect(
        "参与比较的方式",
        list(MODES),
        ["vector_rerank", "hybrid", "hybrid_rerank"],
        format_func=MODES.get,
    )
    with st.expander("评估设置"):
        options = retrieval_options(evaluation=True)
    if st.button("运行固定问题集", type="primary", disabled=not selected):
        with st.spinner("正在运行固定问题集…"):
            if ui.request(
                API,
                "POST",
                "/v1/evaluations",
                json=dict(modes=selected, **options),
                timeout=3600,
            ):
                st.success("评估已完成，结果已保存。")
    report = ui.saved_report(
        API,
        ROOT / "reports" / "evaluation",
        ("ui_evaluation.json", "window_evaluation.json", "rerank_comparison.json"),
    )
    if report:
        st.dataframe(
            [{"方式": MODES[m], **v} for m, v in report["summary"].items()],
            hide_index=True,
        )
        case = st.selectbox(
            "查看问题", list(dict.fromkeys(r["question"] for r in report["results"]))
        )
        for row in report["results"]:
            if row["question"] == case:
                with st.expander(MODES[row["mode"]], expanded=True):
                    st.write(
                        row.get("generation", {}).get(
                            "answer", row.get("generation_error", "仅检索")
                        )
                    )
                    st.json(row["hits"], expanded=False)


ui.setup("HybridRAG 检索工作台", ":material/search:")
ui.header(
    "HybridRAG 检索工作台", "小艺文档 · 混合检索与证据问答", [(len(MODES), "检索方式")]
)
page = ui.navigation(["知识库问答", "知识库管理", "对照评估"])
if page == "知识库问答":
    query_page()
elif page == "知识库管理":
    manage()
else:
    evaluations()
