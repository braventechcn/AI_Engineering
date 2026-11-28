# 用实体关系找回多跳问答的第二篇文章

HotpotQA 的 bridge 题经常省略中间实体。例如，问题只提到演出场馆，并询问所在城市的别称。场馆条目给出城市名，城市条目才给出别称。如果用户原问题和城市条目的词面相似度很低，一次混合检索可能把后者排在上下文预算之外。本实验在相同的混合检索起点上增加一次实体邻居遍历，测量这一步能补回多少证据。实验报告保存在本地 `reports/`，语料和标注位于项目根目录的 `data/hotpotqa_bridge_32/`。

## 目录与职责

`app.py` 和 `api.py` 分别是 Streamlit 与 FastAPI 入口。`src/` 包含配置、图构建、查询服务、评估与 CLI，`tests/` 放置自动化测试，`storage/` 和 `reports/` 分别保存本地索引与评估产物。新建空库可在“知识库管理”中导入文档。复现固定题集需准备 `data/hotpotqa_bridge_32/corpus/`、`titles.json` 和 `evaluation.jsonl`。

## 两条检索路径

1. **建立共享片段索引。** 本实验在 `src/loaders.py` 读取文档，`src/pipeline.py` 完成 LlamaIndex 文本切分与建库，`src/retrieval.py` 实现向量与 BM25 融合召回。两组读取同一份索引，片段上限 512 tokens，重叠 64 tokens。索引存储在本实验内。
2. **从文章建图。** 每个条目标题代表一个实体。先匹配正文中出现的其他条目标题或无歧义别名，再让模型根据出现位置和前一句判断是否存在有方向的关系。每条边保存两端实体、关系标签、来源片段、句子序号和原句。图以 JSON 持久化，查询时构造正向和反向邻接表。标题匹配决定了关系抽取的上限，语料中没有独立条目的概念不能作为图的中间顶点。
3. **按同一原题检索。** 向量和 BM25 各取 20 个候选，复用原实验的倒数排名融合（RRF）得到前 20。混合组直接取前 5。图组保留前 2 个种子片段，沿有出处的边查一层邻居，至多加入 2 个不同的邻接条目，再按原混合排名补足 5 个片段。候选邻居先按问题与关系原句、谓词的共有词数排序，同分时参考原片段排名和种子排名。邻居可以来自混合前 20 以外。
4. **在相同预算下生成答案。** 两组使用同一证据打包器、4096-token 上限和同一英文短答案提示词，均关闭 Rerank。模型只收到编号文章片段和原题，边标签用于检索，不作为额外事实传入。证据完全相同时复用同一次回答。最后再按标准答案和原句标注评分。

这里的“两跳”指问答需要串联两条事实，例如“场馆位于某城市”和“该城市称为某别称”。其中一次跨文档图遍历，就可以把包含这两条事实的文章放进同一上下文。知识图的顶点是条目实体，共享向量索引的 Node 是文本片段，两者通过来源文件和片段 ID 对应。

课程示例中的实体与关系抽取、关系方向、路径查询，以及从命中实体展开邻居和原文的做法分别见 `references/week03代码合集/week03/code/graphrag_demo.py` 和 `references/week03代码合集/week03/code/graphrag_no_embedding.py`。此处将实体范围限定为语料内的百科条目，保留句级出处，用本地邻接表完成查询。

## 运行与复查

在实验目录运行以下命令（Python 3.13）。在仓库中使用项目根目录的 `.env` 和 `data/`；单独复制本实验时，在当前目录放置这两个路径。也可直接在进程环境中提供凭据。使用 DashScope 时配置 `DASHSCOPE_API_KEY` 及控制台提供的 `DASHSCOPE_BASE_URL`。固定题集使用前述本地语料和标注，实时知识库可从空目录开始上传文档。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export EMBEDDING_PROVIDER=dashscope LLM_PROVIDER=dashscope
python -m src.main
```

首次执行会建立 `storage/hybrid_index/` 和 `storage/graph.json`。后续运行复用兼容索引与关系图，重新执行问答并写入逐题报告 `reports/comparison.json`。云端模型更新可能改变重新抽取的边或新生成的回答。

要查看一次已完成的问答，可离线复查场馆案例。也可提交一条新问题实时查询。

```bash
python -m src.main --inspect 5a8b63fa55429950cd6afcd7
python -m src.main --question "What is the nickname of the city where Darling's Waterfront Pavilion is located?"
```

`hybrid.candidate_pool` 保存融合前 20 名及其通道分数，`ranking` 是每组送入打包器的排名，`evidence` 是实际传入生成器的有序片段。引用编号从 1 开始，按 `evidence` 的顺序解释。`graph.paths` 记录种子、候选片段、原边的方向及关系原句。关系边的 `sentence` 和标注的 `sentence_index` 均从 0 开始。

## 本地页面与 REST API

有评估报告时，蓝色工作台默认展示已保存的场馆问答，支持按图扩展的得失筛题、展开两组原文、查看图边及其出处，以及对照全部题与新增题的指标。“实时提问”经 HTTP 调用 FastAPI，并显示该次查询的知识库版本。[工作台](http://127.0.0.1:8518/) · [API 文档与交互调试](http://127.0.0.1:8519/docs)

两个终端都进入本实验目录，使用同一虚拟环境。

```bash
# 终端一：后端
source .venv/bin/activate
EMBEDDING_PROVIDER=dashscope LLM_PROVIDER=dashscope python -m uvicorn api:app --host 127.0.0.1 --port 8519

# 终端二：页面
source .venv/bin/activate
streamlit run app.py
```

在本目录执行 `python -m unittest discover -s tests` 可运行离线测试。蓝色主题位于 `.streamlit/config.toml` 和 `src/ui.py`，热更新逻辑位于 `src/knowledge_base.py`。

| 方法与资源 | 行为 |
| --- | --- |
| `GET /v1/reports`、`GET /v1/reports/{name}` | 列出或读取归档报告，页面可在后端离线时复查本地副本。 |
| `GET /health` | 进程存活检查。 |
| `GET /v1/knowledge-base` | 当前状态、是否可查、已发布版本、文档数、片段数、关系数及检查间隔。 |
| `GET /v1/documents` | 当前已发布版本的源文件列表。 |
| `PUT /v1/documents/{相对路径}` | 以请求体原始字节新增或替换文件，原子落盘后返回 202。 |
| `DELETE /v1/documents/{相对路径}` | 删除源文件并安排重建，返回 202。 |
| `POST /v1/knowledge-base/reindex` | 唤醒后台线程立即核对文件内容，无变化时复用原版本。 |
| `POST /v1/queries` | 接收含 `question` 的 JSON，返回 `revision` 与两组 `outputs`，包括实际上下文和图路径。 |

服务默认每 5 秒比对源文件的 SHA-256，能发现直接在磁盘上进行的增删改和重命名。写入 API 会立即唤醒检查。向量索引复用未变化片段的向量，随后对新版语料重新链接与抽取关系，以涵盖“旧文章提及新条目”等跨文件变化。后台完成两者并复核文件指纹后，一次替换内存中的查询快照。在途查询持有它开始时的快照。重建失败时状态为 `error`，已有版本继续服务，后续轮询重试；源目录清空后状态为 `empty`，查询返回 503。

默认监控本实验的 `data/hotpotqa_bridge_32/corpus/`。可通过 `GRAPH_RAG_CORPUS` 和 `GRAPH_RAG_STORAGE` 指向一对独立的语料及存储目录，用于自有数据；`GRAPH_RAG_POLL_SECONDS` 设置间隔，页面的 `GRAPH_RAG_API_URL` 设置服务地址。服务按本地单 worker 运行。支持有文本的 Markdown、PDF、DOCX 及独立 CSV、XLSX。HotpotQA 的 Markdown 使用原句下标；其他格式的关系引用应结合片段的页码、行号或记录位置核对。

```bash
curl -s http://127.0.0.1:8519/v1/knowledge-base
curl -s http://127.0.0.1:8519/v1/queries -H 'Content-Type: application/json' \
  -d '{"question":"Aside from the Apple Remote, what other device can control the program Apple Remote was originally designed to interact with?"}'
```
