# 可评估、可更新的文档知识库问答

使用 LlamaIndex 构建多格式文档 RAG，比较向量检索、BM25 和 RRF 混合检索，并通过固定问题集检查证据召回和答案行为。索引支持持久化、向量复用与源文件增删改更新。

本实验使用项目根目录 `data/huawei_xiaoyi/` 中的 10 份官方支持文档：4 份 Markdown、3 份 DOCX、3 份文本型 PDF。问答范围为功能、操作步骤、使用条件和故障排查。文件由官网正文整理转换，保留来源和适用范围；不是官方发布的 DOCX/PDF 附件。正文没有截图，当前不覆盖扫描件 OCR。

首次克隆后，可从页面添加自己的文档。复现原实验需在本机准备上述语料和 `evaluation/questions.jsonl` 题集。

## 目录与职责

```text
hybrid_rag/
├── app.py                # Streamlit 蓝色工作台
├── api.py                # FastAPI 入口
├── src/
│   ├── config.py          # 根目录 .env、模型适配器与配置指纹
│   ├── knowledge_base.py  # 文档 API、监听和版本切换
│   ├── ui.py              # 蓝色页面组件与 HTTP 客户端
│   ├── service.py         # 绑定索引版本、模型与查询
│   ├── loaders.py         # 五种文件 Reader、表格行与来源定位
│   ├── pipeline.py        # Document → Node、向量复用、索引版本发布
│   ├── retrieval.py       # BM25、向量、RRF、上下文预算与引用校验
│   ├── evaluation.py      # 固定问题集、证据指标与答案检查
│   └── main.py            # inspect / build / query / evaluate
├── evaluation/
│   └── questions.jsonl    # 24 条固定问题与参考证据
├── tests/
│   └── test_experiment.py
├── storage/
│   ├── knowledge_base/    # 当前知识库，CURRENT 指向 revisions/ 下的完整版本
│   └── baselines/         # 历史对照索引
├── reports/
│   ├── inspection/        # 文件解析与切片预览
│   ├── evaluation/        # 固定题集的检索和回答结果
│   ├── queries/           # 单题查询样例
│   └── validation/        # 测试日志与更新验证
└── requirements.txt
```

代码独立于基础示例目录 `rag_demo/`，共享项目虚拟环境、根目录 `.env` 和源文档。评估文件和运行结果都不放入知识库源目录。

五种加载器均继承 LlamaIndex 的 `BaseReader`。例如 `CsvLoader().load_data(path, extra_info={"source": "配额.csv"})` 返回一组 `Document`。目录入口 `load_documents(root)` 通过 `READERS` 按扩展名分发，并以相对路径标识来源。扩展格式时，实现 `load_data(file, extra_info=None)` 并在注册表添加扩展名即可。[LlamaIndex Reader 接口](https://developers.llamaindex.ai/python/framework-api-reference/readers/)

## 安装与运行

在本实验目录执行以下命令（Python 3.13）。在仓库中使用项目根目录的 `.env` 和 `data/`；单独复制本实验时，在当前目录放置这两个路径。也可在进程环境中提供凭据。使用 DashScope 时配置 `DASHSCOPE_API_KEY` 及控制台提供的 `DASHSCOPE_BASE_URL`。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

以下命令均在本实验目录运行。

### 1. 检查解析与切片

```bash
python -m src.main inspect
```

输出文件数、Document 数、Node 数、表格记录数及最大 token 数，并保存 `reports/inspection/inspection.json`。此步骤不调用 Embedding 或生成 API。首次使用 tokenizer 时可能需要下载词表。

检查时重点看：PDF 的表格行是否与原表对应、DOCX 表格是否完整、FAQ 的第一条问答是否保留、章节和页码是否正确。解析错误必须先解决，不能依靠检索模型补救。

### 2. 建库与更新

```bash
python -m src.main build
```

默认读取根目录 `.env` 中的 `EMBEDDING_PROVIDER`。支持 OpenAI、GLM、DashScope 的 OpenAI 兼容 Embedding 配置。生成模型另外读取 `LLM_PROVIDER`，也支持 DeepSeek。真实密钥不写入日志、索引或报告。

本次实测使用 DashScope。若根目录默认渠道与实测渠道不同，可以只覆盖当前终端进程：

```bash
export EMBEDDING_PROVIDER=dashscope
export LLM_PROVIDER=dashscope
python -m src.main build
```

环境变量优先于 `.env`，不需要改写密钥文件。建库和向量查询必须使用相同的 Embedding 模型及服务配置；查询阶段不自动切换渠道。

`build` 的行为：

- 首次运行：解析、切分、向量化并发布索引版本。
- 内容和配置不变：返回 `unchanged`，不再次调用向量服务。
- 新增或修改文件：重新解析当前语料，仅对未缓存的片段正文计算向量。
- 删除文件：新版本不包含对应节点，向量索引与 BM25 同时反映删除。
- 解析器版本、切分参数或 Embedding 配置变化：要求显式 `--rebuild`。

```bash
python -m src.main build --chunk-size 384 --overlap 48 --rebuild
```

更新以“新快照 + 内容向量缓存”实现，不是对数据库逐条原地更新。旧版本在新版本发布成功前保持可读，构建失败不会切换 `CURRENT`。文件锁限制同一索引目录同时只能有一个构建任务。历史版本保留在 `revisions/`，当前查询只加载 `CURRENT` 指定的版本。

为了防止选错空目录时误删整库，不允许发布空语料版本。若要废弃整个知识库，可在停止使用后删除其独立索引目录。查询发现源文件变化时会提示先运行 `build`，不会悄悄使用旧内容。

### 3. 查看检索证据

```bash
python -m src.main query --mode vector --retrieve-only \
  --question "小艺文档助理能上传多大的 PDF？"

python -m src.main query --mode bm25 --retrieve-only \
  --question "小艺文档助理能上传多大的 PDF？"

python -m src.main query --mode hybrid --retrieve-only \
  --question "小艺文档助理能上传多大的 PDF？"
```

输出包括片段正文、文件、章节或页码、分数、命中通道及通道内排名。BM25 查询已有索引不需要 API Key；向量检索会对问题进行向量化，不会重新向量化文档。

### 4. 生成带引用的回答

```bash
python -m src.main query --mode hybrid \
  --question "TXT 文件在文档摘要问答和文档助理中的大小限制一样吗？" \
  --output reports/queries/query_example.json
```

回答返回 `answered`、`clarify` 或 `insufficient`。模型只能使用已传入的证据，关键结论使用 `[1]` 等编号引用。程序校验引用编号与正文引用是否一致；无有效证据时不调用生成模型。

支持 `[1, 2]` 形式的分组引用。JSON 或引用协议不合格时最多请求一次修正，并在结果中记录 `generation_attempts`；仍不合格则报错。批量评估会记录该题的生成失败并继续，失败题不会被当作成功答案计分。

引用编号合法只说明能定位证据，不代表证据一定支持模型的所有结论。仍需核查条件是否遗漏、规则是否跨功能套用，以及回答是否引入证据外的信息。

## 页面与可选重排

两个终端都进入本实验目录，使用同一虚拟环境。

```bash
# 终端一：后端
source .venv/bin/activate
EMBEDDING_PROVIDER=dashscope LLM_PROVIDER=dashscope python -m uvicorn api:app --host 127.0.0.1 --port 8516

# 终端二：页面
source .venv/bin/activate
streamlit run app.py
```

实时问答、文件上传、切分预览、索引设置和评估均经 HTTP 调用后端。知识库默认每 5 秒核对文件内容，文件增删改触发新索引构建；切换完成前，查询继续使用已发布版本。创建文档也可通过 `PUT /v1/documents/{name}`，页面添加文件使用条件写入以保护同名原件。最后一个文件删除后进入空库状态。可使用 `HYBRID_RAG_CORPUS`、`HYBRID_RAG_STORAGE`、`HYBRID_RAG_POLL_SECONDS` 设置本地目录和轮询间隔，`HYBRID_RAG_API_URL` 更改页面后端地址。[工作台](http://127.0.0.1:8517/) · [交互式 API 文档](http://127.0.0.1:8516/docs)

“知识库管理”提供文档和独立表格两种导入通道，并支持调整切分和向量模型。问答页可以设置检索方式、候选数量、最终片段数和证据预算，查看引用正文与通道排名。评估页可以比较多个模式，逐题查看回答和命中片段。页面默认使用本次实测的 DashScope 渠道。

```bash
export EMBEDDING_PROVIDER=dashscope LLM_PROVIDER=dashscope
python -m src.main build
python -m src.main query --mode hybrid_rerank --question "文档摘要问答支持多大的 PDF？"
python -m src.main evaluate --modes vector_rerank hybrid hybrid_rerank --with-answers --output reports/evaluation/rerank_comparison.json
python -m src.main evaluate --modes hybrid --with-answers --output reports/evaluation/window_evaluation.json
python -m evaluation.check_table_input
```

CSV 支持 UTF-8 和 UTF-8 BOM，使用逗号分隔。XLSX 按工作表读取，公式以表达式保存。每张表的首个非空行为表头，每条数据记录独立保留列名、单元格换行、文件名和行号。CSV 行号表示逻辑记录序号。超过片段预算的记录继续切分，保留相同的记录定位。历史通用切分对照保存在本地 `reports/RESULTS.md`。

文档解析保留章节和内嵌表格。排序使用原章节片段。命中相邻短正文时，将所属局部窗口交给回答模型，共享窗口的证据在装入上下文时去重。原文组合以片段上限的四分之三作为正文预算，加上文档信息后仍须满足完整片段上限。评估报告的 metrics 使用原始命中正文，expanded_metrics 使用扩展正文。每节保留标题、出处和来源 ID。跨文件、跨 PDF 页、表格行分别处理。

`vector_rerank` 将向量候选直接送入重排模型。`hybrid_rerank` 先用 RRF 把两路结果融合到相同候选数，再由模型选出最终 Top K。结果保留重排前名次和通道分数。选择这两个模式时，服务失败会报告错误，以便确认比较中每次重排都确实执行。

重排复用根目录 `.env` 的 DASHSCOPE_API_KEY 和 DASHSCOPE_BASE_URL 所指定的服务主机，调用 `/compatible-api/v1/reranks`，默认模型为 `qwen3-rerank`，可通过 DASHSCOPE_RERANK_MODEL 选择该接口支持的文本模型。[百炼重排接口](https://help.aliyun.com/zh/model-studio/text-rerank-api)

## 解析与切分

| 格式 | 解析方式 | 来源定位 |
| --- | --- | --- |
| Markdown | 按标题组织正文；表格按行恢复字段含义 | 章节、原文件行范围 |
| DOCX | 按文档原顺序读取段落与表格 | 章节、块序号、表格行 |
| PDF | 提取文本层；识别有边框的表格并从普通正文中排除重复内容 | 物理页码、页内表格行 |

`Document` 表示一个章节、页面内文本段或表格记录；`Node` 是最终检索片段。表格行转为 `文档类型：.pdf；大小限制：150M；页数限制：最多100页`，避免把数值与列名分开。无表头的两列问答表使用“问题”和“回答”作为字段。

片段正文包含文档标题、章节和适用范围。文件路径、定位信息和官网 URL 放在 metadata，默认不重复参与 Embedding。ID 由来源、位置和内容确定，便于追踪同一版本中的节点。

默认 `chunk_size=512`、`overlap=64`，采用 `cl100k_base` 计算预算；token 数不等于汉字数，也不承诺与渠道计费 tokenizer 一致。标题和适用范围会占用预算。短表格记录保持完整，超长单行仍按预算拆分。PDF 跨页文本不会自动拼接，复杂无边框表格、多栏排版和扫描件需要额外解析策略。

## 检索与上下文

1. 向量检索使用持久化的 LlamaIndex `VectorStoreIndex`。
2. BM25 使用中文搜索分词，对相同的 Node 建立词项统计。
3. 混合检索先分别取候选，再按 Node ID 去重并执行 Reciprocal Rank Fusion。

```text
RRF(d) = Σ 1 / (60 + rank(d))
```

排名从 1 开始，每个通道对同一节点只贡献一次分数。RRF 使用排名，避免把 BM25 分数和向量相似度直接相加。通道原始分数单独保留，融合过程不修改原始结果。

默认每路 `candidate_k=20`，最终 `top_k=5`。生成前去除同来源重复正文，并按 `context_budget=4096` tokens 装入证据；不截断一个片段的后半部分来填满预算。未装入的片段不分配引用编号。该预算仅针对证据，模型还需要容纳系统提示词、问题和输出。

基线使用相同切片和最终 Top K 比较三种检索方式。可选重排在候选召回后执行。RRF 分数不能作为“答案正确率”或跨模型通用的拒答阈值。

## 固定问题评估

```bash
# 同一批问题比较三种检索方式；不调用生成模型
python -m src.main evaluate --output reports/evaluation/retrieval_evaluation.json

# 混合检索的完整回答检查
python -m src.main evaluate --modes hybrid --with-answers \
  --output reports/evaluation/answer_evaluation.json
```

24 条问题包括 20 条有参考证据的问题、2 条需要澄清的问题和 2 条无依据问题。源文档覆盖三种格式，包含口语改写、相近功能、表格限制及跨文档比较。

`questions.jsonl` 每条记录包含问题、预期状态、参考回答、证据组和答案要点。一个证据组代表一个必要事实；组内可以列出等价来源，组间要求同时覆盖。证据以源文件和原文短语定位，不绑定某次运行的 Node ID。

**检索和生成只接收问题，不接收参考答案或 gold 来源。** 全部问题都在同一个完整知识库中检索。无依据和澄清问题不计入证据召回指标，单独检查回答行为。

| 指标 | 含义 |
| --- | --- |
| Hit@K | 至少命中一个必要证据组的问题比例 |
| Evidence Recall@K | 每个问题找回的必要证据组比例，再对问题取平均 |
| All Evidence@K | 所有必要证据组均被覆盖的问题比例 |
| MRR@K | 首个独立覆盖一个证据组的片段排名倒数；未命中记 0 |
| status_match_rate | 返回状态与预期状态一致的比例，不等同于回答准确率 |

答案关键词覆盖率仅用于筛查漏答，不能替代语义判断；报告中的 `semantic_correctness` 明确标为需人工检查。引用支持度、事实完整性和幻觉需要结合实际回答核对。

报告记录索引版本、语料指纹、问题集指纹、模型标识和参数。进程内会复用同一问题的向量，因此记录的逐次检索耗时包含不同缓存状态，不用于宣称某种检索方式更快。这是小规模开发评估集，没有独立留出测试集，结果不能外推为通用性能排名。

## 验证

```bash
python -m unittest discover -s tests -v
```

自动化测试使用本地模拟向量验证索引生命周期，使用真实文件验证解析结果，不调用远程 API。真实检索与问答通过上述 CLI 单独验证。结果和已知问题记录在本地 `reports/RESULTS.md`。

## 参考实现与取舍

| 参考位置 | 本实验采用的逻辑 |
| --- | --- |
| 课程 `p17`、`p22`、`p23`、`p27` | Document / Node 分工、自定义 loader、显式切分与来源关系 |
| 混合检索示例（`references/week03代码合集/week03/code/P35-es混合检索的典型demo.ipynb`） | 稠密和稀疏两路召回、RRF 排名融合 |
| local RAG 建库（`references/week03代码合集/week03-local-rag/create_kb.py`） 与 查询（`references/week03代码合集/week03-local-rag/chat.py`） | 建库与查询分离，索引持久化后复用 |
| QAnything 检索器（`references/week03代码合集/week03-qanything/qanything_kernel/core/retriever/parent_retriever.py`） | 标题增强、两路候选、来源追踪和去重 |
| QAnything 问答链路（`references/week03代码合集/week03-qanything/qanything_kernel/core/local_doc_qa.py`） | 召回与生成分离、上下文 token 预算与证据组织 |

这里使用本地索引和 BM25，便于检查每一步数据。QAnything 参考代码中的向量与全文检索先合并候选，再按配置使用重排模型；RRF 融合来自课程混合检索示例，不将它误称为 QAnything 原有算法。

参考代码中的重排分数阈值 `0.28` 与相对差值过滤依赖其模型与流程，不用于本实验的向量、BM25 或 RRF 分数。部分参考实现的注释与实际后端不完全一致，判断行为以可执行代码为准。

接口资料：[LlamaIndex RRF 示例](https://developers.llamaindex.ai/python/examples/low_level/fusion_retriever/)、[pdfplumber 官方说明](https://github.com/jsvine/pdfplumber)。
