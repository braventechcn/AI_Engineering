<p align="center"><strong>AI Engineering</strong></p>
<h1 align="center">面向生产的 RAG 系统与多 Agent 协同平台</h1>

<p align="center">从一份文档的第一条引用，到多个智能体之间的一次任务交接</p>

<p align="center">
  <a href="#first-run">动手入门</a> ·
  <a href="#rag-track">RAG 系统</a> ·
  <a href="#agent-track">Agent 协同</a> ·
  <a href="#engineering">工程案例</a>
</p>

这是一套给 AI 应用初学者的 Python 实践课程。**RAG（检索增强生成）**让程序先找到原文，再让模型根据证据回答。**Agent（智能体）**负责执行任务，可以调用工具、读取已有状态，并把结果交给下一个角色。

你会在这些项目中遇到具体的工程问题。文档改了，怎样更新索引？用户重复提交退款，怎样避免重复办理？写作任务中断，怎样从上一次审核继续？你可以分别运行七个项目，再沿着这些问题阅读实现。

<a id="first-run"></a>

## 第一次运行 · 看一份制度怎样变成检索片段

从仓库根目录运行下面的命令。示例使用 Python 3.13 和仓库自带的中文制度文件，预览阶段无需模型密钥。首次安装依赖或下载分词词表时需要联网。

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r 01_rag_data_engineering/rag_demo/requirements.txt
python 01_rag_data_engineering/rag_demo/rag_demo.py --inspect
```

```text
INFO Loaded 11 Documents, Split into 11 Nodes
```

**为什么一份文件会显示 11 个 Document？** 默认读取器按章节等结构把文件读成 11 条记录（Document），再把每条记录切成可检索的片段（Node）。在这份示例和默认切分参数下，恰好得到 11 个 Node。向下看第一条片段的 `metadata`，用 `source` 找文件、`section` 找章节、`line_start` 和 `line_end` 找来源章节的行范围。这样就能从终端输出走回原文。[对照制度原文](data/公司员工休假福利管理制度.txt) · [继续配置向量模型并生成回答](01_rag_data_engineering/rag_demo/README.md)

<a id="rag-track"></a>

## 学习路线一 · 让答案有据可查

```mermaid
flowchart LR
    D["文档"] --> N["带来源的片段"]
    N --> H["检索相关片段"]
    Q["问题"] --> H
    H -->|直接选取| E["编号证据"]
    H --> G["沿文章关系补充证据"]
    G --> E
    E --> A["带引用的回答"]
    classDef input fill:#edf4ff,stroke:#58749b,color:#172f4d
    classDef evidence fill:#e6f5ee,stroke:#4a8166,color:#123c2c
    class D,Q input
    class E,A evidence
```

| 项目 | 带着什么问题读 | 动手验证 |
| --- | --- | --- |
| [基础 RAG](01_rag_data_engineering/rag_demo/README.md) | 回答里的一条引用怎样指回制度原文？ | 对照预览中的章节和行范围，再看检索结果怎样被编成 `[1]`、`[2]` |
| [Hybrid RAG · 混合检索](01_rag_data_engineering/hybrid_rag/README.md) | 一个表格里列了多种文件格式，怎样找到 **PDF** 对应的那一行？ | 对照关键词检索（BM25）和向量检索的两路名次，查看融合排序后哪条证据被回答引用 |
| [Graph RAG · 跨文档问答](01_rag_data_engineering/graph_rag/README.md) | 场馆文章给了城市名，要回答城市的昵称，还缺哪篇文章？ | 在同一道题中对照混合组和图组，看城市条目怎样从候选第 9 位进入图组第 3 位 |

<a id="agent-track"></a>

## 学习路线二 · 让多个角色完成一项任务

可以先从订单客服理解**状态**。客户说「确认退款」时，系统需要知道是哪笔订单、上轮补齐了什么信息。再进入写作项目，看任务状态如何在研究员、撰稿人、审核员和编辑之间传递。

| 项目 | 可以亲手做的实验 | 重点观察 |
| --- | --- | --- |
| [订单客服](02_customer_service/README.md) | 查询演示订单，再用多轮对话补齐退款资料 | 会话状态、重复请求处理、模型与插件版本切换 |
| [多 Agent 协作写作](03_multi_agent_collaboration/README.md) | 提交一个主题，沿着资料、草稿和审核意见追踪成稿 | 研究员通过 MCP（模型上下文协议）调用资料工具；审核员决定补资料、改稿或交给编辑 |
| [狼人杀 · LangGraph](Werewolf_Game/README.md) | 用本地脚本运行教学局，查看某个座位发言时能读到的历史 | 主持人按状态图推进阶段，每个座位只检索自己可见的事件 |
| [狼人杀 · AutoGen Core](Werewolf_Game_AutoGen/README.md) | 用相同规则和种子运行两种实现，对照同一轮发言与选票 | 主持人和玩家通过定向消息交互，可从接收回执核对谁收到了哪条消息 |

<a id="engineering"></a>

## 工程案例 · 用结果检验实现

| 工程问题 | 可以从哪里验证 |
| --- | --- |
| **更新一份文档，需要重新计算多少向量？** | 连续构建两次，比较 `embedded`、`reused` 和 `revision`，再跟踪发布新索引时 `CURRENT` 的切换。[构建与复用](01_rag_data_engineering/hybrid_rag/src/pipeline.py) |
| **找齐证据，模型就一定能答对吗？** | 32 道配对题中，图组有 27 道找齐标注原句，18 道答案精确匹配。用「场馆总容量和座席数」一题分别检查检索与回答。[实验结果与逐题解读](01_rag_data_engineering/graph_rag/reports/RESULTS.md) |
| **服务换版本，之前办到一半的退款怎么办？** | 回归测试在旧版本发起退款，发布新版本并重启服务，再核对旧会话、新会话和重复提交的结果。[客服版本回归测试](02_customer_service/tests/test_releases.py) |
| **写作流程中途失败，要从哪一步恢复？** | 查看工作流怎样将阶段产物存入 SQLite，再读恢复测试，核对重启后哪些步骤会继续执行。[写作工作流](03_multi_agent_collaboration/src/workflow.py) · [恢复测试](03_multi_agent_collaboration/tests/test_workflow.py) |

各项目的 README 提供独立的启动命令和依赖说明。运行云端模型时，从根目录的配置模板填写所用渠道；复查已有的问答报告、图检索对照和牌局回放，可直接读取仓库中的样例。[模型配置模板](.env.example) · [实验语料与回放](data/)
