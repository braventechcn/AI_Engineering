"""检索工作台共用的蓝色布局、HTTP 客户端与知识库操作。"""

import json
from html import escape
from pathlib import Path
from urllib.parse import quote
import httpx
import streamlit as st


STYLE = """
<style>
.stMainBlockContainer{max-width:1220px;padding:2.1rem 2.2rem 4rem}
[data-testid="stHeader"]{background:transparent}
[data-testid="stAppViewContainer"]{background:#f4f8ff}
.gr-head{background:linear-gradient(105deg,#112f59 0%,#174781 75%,#215893 100%);
 color:#fff;border-radius:18px;padding:30px 36px;display:flex;align-items:center;
 justify-content:space-between;gap:24px;margin-bottom:5px}
.gr-head h1{color:#fff;font-size:clamp(28px,3vw,39px);font-weight:720;padding:0;line-height:1.35}
.gr-head p{color:#dceafa;margin:6px 0 0;font-size:16px}
.gr-stats{display:flex;gap:24px}.gr-stats div{display:grid;gap:2px}
.gr-stats b{color:white;font-size:26px;line-height:1.25;font-variant-numeric:tabular-nums}
.gr-stats span{color:#dceafa;font-size:14px}
.gr-card,.gr-answer,.gr-path{background:white;border:1px solid #cbdbea;border-radius:13px;padding:18px 22px;color:#172f51}
.gr-card strong{font-size:20px;line-height:1.45;display:block}
.gr-card small,.gr-answer small,.gr-path small{font-size:14px;color:#46678b;display:block;margin-bottom:5px}
.gr-card p,.gr-answer p{margin:7px 0 0}
.gr-answer{border-top:4px solid #80a0c8;height:100%}.gr-answer.graph{border-top-color:#1973d4}
.gr-answer strong{display:block;font-size:20px;overflow-wrap:anywhere}
.gr-path{margin:8px 0;background:#eaf3ff;border-color:#c2d8f4}
.gr-nodes{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
.gr-node{background:white;color:#123c6c;padding:7px 12px;border-radius:8px;font-weight:650}
.gr-edge{color:#254f7a;font:14px ui-monospace,monospace}.gr-path p{margin:9px 0 0}
.gr-metric{background:white;padding:18px 20px;border-radius:12px;border:1px solid #cbdbea;margin-bottom:4px}
.gr-metric strong{font-size:18px}.gr-bar{height:7px;background:#e8eff8;border-radius:9px;overflow:hidden;margin:3px 0 9px}
.gr-bar i{height:100%;display:block;background:#7a9cc6}.gr-bar.graph i{background:#1973d4}
.gr-label{display:flex;justify-content:space-between;gap:8px;margin-top:8px;font-size:14px;color:#335579}
@media(max-width:720px){.stMainBlockContainer{padding:1.8rem 1rem 3rem}.gr-head{align-items:start;flex-direction:column;padding:22px;gap:15px}.gr-stats{gap:22px}.gr-stats b{font-size:21px}}
</style>"""


def setup(title, icon):
    """
    初始化页面尺寸和本实验的蓝色样式

    Params:
        title: 界面上显示的标题
        icon: 页面图标
    """
    st.set_page_config(page_title=title, page_icon=icon, layout="wide")
    st.html(STYLE)


def header(title, subtitle, stats):
    """
    显示实验名称及可核对的规模统计

    Params:
        title: 界面上显示的标题
        subtitle: 标题下的说明文字
        stats: 要显示的标签和值
    """
    items = "".join(
        f"<div><b>{escape(str(n))}</b><span>{escape(label)}</span></div>"
        for n, label in stats
    )
    st.html(
        f'<header class="gr-head"><div><h1>{escape(title)}</h1><p>{escape(subtitle)}</p></div><div class="gr-stats">{items}</div></header>'
    )


def navigation(tabs):
    """
    使用相同的单选导航切换工作区

    Params:
        tabs: 供用户选择的工作区名称

    Returns:
        当前选择的工作区名称
    """
    return st.segmented_control(
        "工作区", tabs, default=tabs[0], required=True, label_visibility="collapsed"
    )


def request(api, method, route, timeout=30, **kwargs):
    """
    调用 REST 资源并在页面显示可恢复的连接或请求错误

    Params:
        api: 后端服务的基础地址
        method: HTTP 请求方法
        route: 相对于 API 基础地址的资源路径
        timeout: 请求超时秒数
        kwargs: 传给 HTTP 客户端的请求参数

    Returns:
        解码后的 JSON 数据，请求失败时在页面显示错误并返回 None
    """
    try:
        response = httpx.request(method, api + route, timeout=timeout, **kwargs)
        response.raise_for_status()
        return response.json()
    except httpx.HTTPStatusError as exc:
        try:
            detail = exc.response.json()["detail"]
        except (ValueError, KeyError):
            detail = ""
        message = detail if isinstance(detail, str) else "请检查请求参数"
        st.error(f"服务返回 HTTP {exc.response.status_code}。{message}")
    except (httpx.RequestError, ValueError):
        st.error("未能读取 API 响应，请检查后端连接后重试。")


def status(api):
    """
    展示后台监听状态、正在提供查询的快照及更新错误

    Params:
        api: 后端服务的基础地址

    Returns:
        接口状态字典，无法连接时返回 None
    """
    state = request(api, "GET", "/v1/knowledge-base", timeout=4)
    if state is None:
        st.button("刷新状态")
        return None
    names = {
        "ready": "已就绪",
        "indexing": "正在更新",
        "starting": "正在启动",
        "empty": "语料为空",
        "error": "更新失败",
    }
    st.caption(
        f"知识库{names[state['state']]}　·　{state['documents']} 个源文件　·　{state['nodes']} 个片段　·　每 {state['poll_seconds']:g} 秒检查更新"
    )
    if state["error"]:
        st.warning(
            f"最近一次更新失败（{state['error']}）。"
            + ("当前查询沿用上一个完整版本。" if state["serving"] else "等待成功建库。")
        )
    return state


def knowledge_base(api):
    """
    通过本实验的 REST 接口上传文档、检查更新并列出已发布的文件

    Params:
        api: 后端服务的基础地址

    Returns:
        知识库状态，服务不可达时返回 None
    """
    state = status(api)
    if state is None:
        return None
    channel = st.radio(
        "导入通道", ["文档（MD、DOCX、PDF）", "表格（CSV、XLSX）"], horizontal=True
    )
    formats = ["md", "docx", "pdf"] if channel.startswith("文档") else ["csv", "xlsx"]
    upload = st.file_uploader("选择源文件", type=formats)
    add, check = st.columns(2)
    if add.button("添加文档", disabled=upload is None):
        name = quote(Path(upload.name).name, safe="")
        if (
            request(
                api,
                "PUT",
                f"/v1/documents/{name}",
                content=upload.getvalue(),
                headers={
                    "Content-Type": "application/octet-stream",
                    "If-None-Match": "*",
                },
            )
            is not None
        ):
            st.success("文档已接收，后台正在检查索引更新。")
    if check.button("立即检查更新"):
        if request(api, "POST", "/v1/knowledge-base/reindex") is not None:
            st.success("已通知后台检查语料。")
    if state["revision"]:
        st.caption(f"当前查询版本 {state['revision']}")
    with st.expander("已发布的源文件"):
        result = request(api, "GET", "/v1/documents")
        if result is not None:
            st.dataframe(
                [{"文件": name} for name in result["documents"]], hide_index=True
            )
    return state


@st.cache_data(show_spinner=False, max_entries=12)
def _read_report(api, folder, name, version, offline):
    """
    以发布版本区分缓存，离线模式可复查随实验保留的本地归档

    Params:
        api: 后端服务的基础地址
        folder: 本地评估报告目录
        name: 请求的资源名称
        version: 区分报告缓存的版本标识
        offline: 是否从本地归档读取

    Returns:
        从 HTTP 接口或本地文件加载的报告内容
    """
    if offline:
        return json.loads((folder / name).read_text())
    return (
        httpx.get(f"{api}/v1/reports/{quote(name)}", timeout=30)
        .raise_for_status()
        .json()
    )


def saved_report(api, folder, names, select=True):
    """
    优先读取服务端报告，后端不可达时，可只读复查本地报告

    Params:
        api: 后端服务的基础地址
        folder: 本地评估报告目录
        names: 离线模式允许读取的报告名
        select: 是否显示报告选择器

    Returns:
        所选报告的内容，没有可用报告或读取失败时返回 None
    """
    try:
        entries = (
            httpx.get(api + "/v1/reports", timeout=3)
            .raise_for_status()
            .json()["reports"]
        )
        offline = False
    except httpx.HTTPError:
        entries = [
            {"name": n, "version": (folder / n).stat().st_mtime_ns}
            for n in names
            if (folder / n).is_file()
        ]
        offline = True
    if not entries:
        return None
    if offline:
        st.caption("正在查看本地归档的评估报告。")
    versions = {entry["name"]: entry["version"] for entry in entries}
    name = (
        st.selectbox("已保存的结果", list(versions)) if select else entries[0]["name"]
    )
    try:
        return _read_report(api, folder, name, versions[name], offline)
    except (httpx.HTTPError, OSError, ValueError):
        st.error("报告读取失败，请刷新后重试。")
        return None
