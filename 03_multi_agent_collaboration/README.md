# 多 Agent 协作写作

输入写作主题，获取带引用的中文文章。研究、撰稿、审核与编辑由 LangGraph 编排，研究员通过独立 MCP 服务搜索资料并读取原文。

## 架构

| 角色 | 代码入口 | 交付与交接 |
| --- | --- | --- |
| 研究员 | `ResearcherAgent.collect_sources` | 通过 MCP 发现 `search_sources` 和 `read_source`，先取得来源 ID，再读取正文。 |
| 撰稿人 | `WriterAgent.write_draft` | 依据研究员交付的材料编写初稿，每段附来源 ID。 |
| 审核员 | `ReviewerAgent.review_article` | 核查主张与引用。证据不足时交回研究员，表述失实时退回撰稿人。 |
| 编辑 | `EditorAgent.edit_draft` | 润色通过审核的稿件，交由审核员复核，随后生成带来源编号的 Markdown。 |

`WritingWorkflow` 使用 LangGraph 的 `StateGraph(WritingState)` 编排四个节点。每个节点完成后将产物和下一阶段一并存入 SQLite。任务状态、研究计划、草稿与审核意见的字段定义集中在 `schemas.py`。[状态图](src/workflow.py) · [交接数据](src/schemas.py) · [角色实现](src/agents.py)

`ResearchMCPClient` 通过 MCP Python SDK 的 Streamable HTTP 发现和调用研究工具。`StructuredChatClient` 封装远程模型请求，并按每个角色的输出类型校验结果。[MCP 客户端](src/mcp_client.py) · [研究工具服务](mcp_servers/research.py) · [模型客户端](src/model_client.py)

## 启动

在本目录执行。使用 Python 3.11 或更高版本，以下三个进程在各自的终端运行。

```bash
uv sync --frozen --extra ui --extra test
.venv/bin/python -m scripts.seed_data
.venv/bin/python -m mcp_servers.research --port 8532  # 资料服务
.venv/bin/python -m uvicorn api:app --port 8530       # 写作 API
.venv/bin/python -m streamlit run app.py              # 页面
```

使用标准 `venv` 时，也可依次执行 `python3 -m venv .venv` 和 `.venv/bin/python -m pip install -e '.[ui,test]'`，再执行上面的数据生成与启动命令。

资料位于仓库根目录 `data/multi_agent_collaboration/sources.json`，包含 8 条标明来源的自撰教学资料。搜索范围是这份本地资料库。默认离线模式使用抽取式写作和确定性的审核逻辑，便于复现。将写作 API 的环境变量设为 `WRITING_MODEL_MODE=remote` 和 `LLM_PROVIDER=dashscope`，并在根目录 `.env` 配置凭据，即可由真实聊天模型执行四个角色。[写作工作台](http://127.0.0.1:8531/) · [API 文档](http://127.0.0.1:8530/docs)

## 任务与恢复

```bash
curl -sS http://127.0.0.1:8530/v1/tasks --json \
  '{"topic":"用两段文字说明 RAG 与工具调用在客服场景分别解决什么问题，并引用来源。"}'
```

接口返回 HTTP 202 和任务 ID。通过 `GET /v1/tasks/{id}` 查看进度，或在页面下载成稿。MCP 临时连接失败会有限重试。失败或中断后可用 `POST /v1/tasks/{id}/resume` 从最近一次完成的阶段接续。稿件达到返工上限时进入 `needs_review`，审核意见保留在任务记录中。

## 验证

在本目录执行 `.venv/bin/python -m pytest -q`。测试启动独立的 MCP 工具进程，验证发现、读取、成稿引用、审核退回和同一任务的并发保护。恢复测试在编辑阶段注入故障，用新的运行器完成同一任务，核对之前的研究和撰稿阶段只执行一次。[工作流测试](tests/test_workflow.py) · [API 测试](tests/test_api.py)
