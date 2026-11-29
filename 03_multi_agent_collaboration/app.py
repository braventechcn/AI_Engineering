"""研究写作工作台，查看各 Agent 交接的材料、审核意见和成稿。"""

import os

import httpx
import streamlit as st

API_BASE_URL = os.getenv("WRITING_API_URL", "http://127.0.0.1:8530").rstrip("/")
st.set_page_config(page_title="协作写作", layout="wide")
STATUS_LABELS = {
    "queued": "排队中",
    "running": "执行中",
    "completed": "已完成",
    "failed": "执行失败",
    "needs_review": "待人工审核",
}


STAGE_LABELS = {
    "research": "研究",
    "write": "撰稿",
    "review": "审核",
    "edit": "润色",
    "done": "结束",
}


def request_api(method, route, **kwargs):
    """调用任务接口，保留后台执行状态。"""
    try:
        with httpx.Client(trust_env=False, timeout=12) as client:
            response = client.request(method, API_BASE_URL + route, **kwargs)
        if response.is_error:
            st.error(f"请求失败（HTTP {response.status_code}）")
            return None
        return response.json()
    except (httpx.HTTPError, ValueError):
        st.error("无法连接写作服务。")
        return None


def render_task(task):
    """分别展示最终文章、研究依据和审核交接记录。"""
    st.subheader(task["topic"])
    st.caption(
        f"{STATUS_LABELS.get(task['status'], task['status'])}  ·  {STAGE_LABELS.get(task['stage'], task['stage'])}"
    )
    article, research, review = st.tabs(["文章", "研究资料", "审核与交接"])
    with article:
        if task.get("article"):
            st.markdown(task["article"])
            st.download_button("下载 Markdown", task["article"], file_name="article.md")
        elif task.get("draft"):
            st.markdown("**初稿**")
            draft = task["draft"]
            st.markdown("### " + draft["title"])
            for claim in draft["claims"]:
                st.write(claim["text"])
                st.caption(" · ".join(claim["citations"]))
        else:
            st.caption("稿件将在研究完成后显示。")
    with research:
        for source in task.get("sources", []):
            with st.expander(source.get("title", source.get("id", "来源"))):
                st.write(source["text"])
                st.caption(f"{source['id']} · {source['origin']} · {source['uri']}")
    with review:
        if task.get("review"):
            st.write(task["review"]["feedback"])
        for event in task.get("events", []):
            st.markdown(
                f"**{STAGE_LABELS.get(event['stage'], event['stage'])} → "
                f"{STAGE_LABELS.get(event['next'], event['next'])}**"
            )
            st.write(event["message"])
    if task.get("error"):
        st.warning(task["error"])
    if task["status"] in ("queued", "running", "failed") and st.button("恢复中断任务"):
        if request_api("POST", f"/v1/tasks/{task['id']}/resume") is not None:
            st.session_state["settled_" + task["id"]] = False
            st.rerun()


st.title("多 Agent 协作写作")
with st.sidebar:
    st.subheader("写作任务")
    tasks = request_api("GET", "/v1/tasks")
    rows = (tasks or {}).get("tasks", [])
    titles = {t["id"]: t["topic"] for t in rows}
    if rows:
        selected = st.selectbox(
            "历史任务", list(titles), format_func=lambda key: titles[key], key="history"
        )
        if st.button("打开任务"):
            st.session_state.active = selected
with st.form("new-task"):
    topic = st.text_area(
        "文章主题与要求", placeholder="比较 RAG 与工具调用，并给出可核查的来源。"
    )
    if st.form_submit_button("开始协作", type="primary") and topic.strip():
        result = request_api("POST", "/v1/tasks", json={"topic": topic})
        if result:
            st.session_state.active = result["id"]
            st.rerun()
if task_id := st.session_state.get("active"):

    @st.fragment(
        run_every=3 if not st.session_state.get("settled_" + task_id) else None
    )
    def render_task_progress():
        """后台执行期间轮询，任务结束后停止自动刷新。"""
        result = request_api("GET", f"/v1/tasks/{task_id}")
        if result:
            render_task(result)
            settled = result["status"] in ("completed", "needs_review", "failed")
            if settled != st.session_state.get("settled_" + task_id, False):
                st.session_state["settled_" + task_id] = settled
                st.rerun()
        if st.button("刷新进度"):
            st.rerun()

    render_task_progress()
