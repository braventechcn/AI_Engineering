"""生成自撰中文资料库。在项目目录运行 python -m scripts.seed_data。"""

import argparse
import json
from pathlib import Path

from src.schemas import DEFAULT_CORPUS

# 每条记录都是本项目的教学材料，标题和来源标识稳定，便于复查引用。
RECORDS = [
    (
        "R01",
        "RAG 的检索与证据",
        ["RAG", "检索增强生成", "知识库", "引用"],
        "检索增强生成（RAG）先从文档集合召回与问题相关的片段，再将原文交给语言模型组织答案。",
        "引用编号应对应实际传入模型的证据片段，单纯命中检索候选不能说明该片段已用于生成。",
    ),
    (
        "R02",
        "工具调用与业务状态",
        ["工具调用", "function calling", "订单", "客服", "tools"],
        "工具调用让模型提出带参数的操作请求，由应用校验参数并执行具体业务函数。",
        "查询订单可以返回当前物流状态，创建退款申请会改变业务记录，重复请求需要幂等处理。",
    ),
    (
        "R03",
        "检索和工具的选择",
        ["RAG", "检索", "工具调用", "区别", "选择"],
        "回答制度条款适合检索文档和引用原文；回答某笔订单的最新状态需要读取业务系统。",
        "同一套客服流程可以先查政策再调用订单工具，两步分别保留原文出处与操作结果。",
    ),
    (
        "M01",
        "MCP 的角色分工",
        ["MCP", "工具发现", "协议", "Host"],
        "模型上下文协议（MCP）区分主机、客户端与服务端，主机通过客户端取得服务端提供的工具。",
        "工具发现返回名称、用途和参数约束，后续调用携带工具名与参数，并取得执行结果。",
    ),
    (
        "M02",
        "Agent 协作中的交接",
        ["AI Agent", "智能体", "多 Agent", "协作", "交接", "写作"],
        "多智能体写作可以拆为资料研究、草拟、证据审核与文字编辑，每个角色有明确的输入与产物。",
        "审核意见可以把缺少资料的任务退回研究员，把措辞或引文错误退回撰稿人。",
    ),
    (
        "M03",
        "图工作流与故障恢复",
        ["LangGraph", "状态图", "恢复", "重试", "Agent", "工作流"],
        "状态图记录当前节点和阶段产物，调整条件边可以实现审核通过、补证和退回改写等路径。",
        "保存已完成阶段的产物后，后续角色调用失败可以从该角色重试，避免重复搜索和撰稿。",
    ),
    (
        "M04",
        "文章引用的审核",
        ["引用", "证据", "审核", "写作", "Agent"],
        "审核文章时，应逐项核对结论和所引证据的内容，同时检查引文能否定位到原始资料。",
        "润色阶段通过保留经过审核的事实和来源编号，可以减少修改文风时引入事实偏差。",
    ),
    (
        "C01",
        "客服会话与版本更新",
        ["客服", "热更新", "会话", "插件"],
        "客服会话可以绑定模型和插件的版本，跨轮确认时继续使用该会话建立时的配置。",
        "候选模型和插件通过健康检查后再发布，加载失败时原有版本仍可处理请求。",
    ),
]


def generate_sources(path: Path = DEFAULT_CORPUS) -> Path:
    """只写入缺失的语料文件，保留用户在本地增补的来源。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    records = [
        dict(
            id=key,
            title=title,
            tags=tags,
            text="\n".join(sentences),
            uri=f"urn:ai-engineering:writing:{key}",
            origin="本项目自撰合成资料",
        )
        for key, title, tags, *sentences in RECORDS
    ]
    try:
        with path.open("x", encoding="utf-8") as output:
            json.dump(records, output, ensure_ascii=False, indent=2)
            output.write("\n")
    except FileExistsError:
        pass
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_CORPUS)
    print(generate_sources(parser.parse_args().output))
