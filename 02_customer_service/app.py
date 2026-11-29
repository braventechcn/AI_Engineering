"""订单客服页面，通过 HTTP 使用会话和运行版本 API。"""

import os
from uuid import uuid4

import httpx
import streamlit as st

API_BASE_URL = os.getenv("CUSTOMER_SERVICE_API_URL", "http://127.0.0.1:8520").rstrip(
    "/"
)
st.set_page_config(page_title="订单客服", layout="wide")


def request_api(method, path, **kwargs):
    """调用客服 API，在页面中显示可恢复的连接或请求错误。"""
    try:
        with httpx.Client(trust_env=False, timeout=120) as client:
            response = client.request(method, API_BASE_URL + path, **kwargs)
        if response.is_error:
            st.error(f"请求失败（HTTP {response.status_code}）")
            return None
        return response.json()
    except (httpx.HTTPError, ValueError):
        st.error("暂时无法访问客服服务，请检查后端连接。")
        return None


def send_message(text):
    """复用未收到响应的消息编号，支持安全重试。"""
    if not st.session_state.get("session_id"):
        session = request_api("POST", "/v1/sessions", json={"customer_id": "demo-user"})
        if session is None:
            return
        st.session_state.session_id = session["session_id"]
        st.session_state.setdefault("known_sessions", {})[session["session_id"]] = (
            session["runtime_version"]
        )
    pending = st.session_state.get("pending_message")
    if not pending:
        pending = {"text": text, "request_id": str(uuid4())}
        st.session_state.pending_message = pending
    result = request_api(
        "POST", f"/v1/sessions/{st.session_state.session_id}/messages", json=pending
    )
    if result is not None:
        st.session_state.last_result = result
        st.session_state.pop("pending_message", None)
        st.rerun()


def render_chat():
    """展示会话记录、可复现的订单样例以及最近一次工具调用。"""
    with st.sidebar:
        st.subheader("订单服务")
        if st.button("新建会话", use_container_width=True):
            for field in ("session_id", "last_result", "pending_message"):
                st.session_state.pop(field, None)
            st.rerun()
        known = st.session_state.get("known_sessions", {})
        if known:
            selected = st.selectbox(
                "切换已有会话",
                list(reversed(known)),
                format_func=lambda sid: f"{sid[:8]} · {known[sid][:8]}",
            )
            if st.button("打开选中会话"):
                st.session_state.session_id = selected
                st.session_state.pop("last_result", None)
                st.session_state.pop("pending_message", None)
                st.rerun()
        st.caption("演示客户 · demo-user")
        st.markdown("**合成订单**")
        st.code(
            "1234567890  查物流\n1234567891  申请退款\n1234567892  开发票",
            language=None,
        )
    session_id = st.session_state.get("session_id")
    if session_id:
        session = request_api("GET", f"/v1/sessions/{session_id}")
        if session:
            st.caption(f"会话 {session_id}  ·  运行版本 {session['runtime_version']}")
            for msg in session.get("messages", []):
                if msg.get("role") in ("user", "assistant"):
                    with st.chat_message(msg["role"]):
                        st.write(msg["content"])
    else:
        st.caption("使用演示订单查询物流、申请退款或开具发票。")
        if st.button("我昨天下的单", type="primary"):
            send_message("我昨天下的单")
    last = st.session_state.get("last_result")
    if last:
        with st.expander("查看最近一轮的状态与工具结果"):
            st.json(
                {k: last.get(k) for k in ("intent", "stage", "slots", "tool_result")}
            )
    pending = st.session_state.get("pending_message")
    if pending and st.button("重试上条消息"):
        send_message(pending["text"])
    if text := st.chat_input("输入订单问题或回复上一步的追问", disabled=bool(pending)):
        send_message(text)


def render_runtime_panel():
    """查看当前版本、发布历史、指标并触发已配置的发布或回滚。"""
    runtime = request_api("GET", "/v1/runtime")
    if runtime is None:
        return
    st.subheader("当前运行版本")
    st.code(runtime["active_version"], language=None)
    with st.expander("配置与发布历史"):
        st.json(runtime)
    if st.button("重新检查模型与插件配置"):
        if request_api("POST", "/v1/runtime/reload") is not None:
            st.rerun()
    with st.form("rollback"):
        version = st.text_input("回滚目标版本")
        if st.form_submit_button("回滚") and version.strip():
            if (
                request_api(
                    "POST", "/v1/runtime/rollback", json={"version": version.strip()}
                )
                is not None
            ):
                st.rerun()
    st.subheader("服务指标")
    metrics = request_api("GET", "/v1/metrics")
    if metrics is not None:
        st.json(metrics)


st.title("订单客服")
page = st.segmented_control("视图", ["在线客服", "运行监控"], default="在线客服")
if page == "运行监控":
    render_runtime_panel()
else:
    render_chat()
