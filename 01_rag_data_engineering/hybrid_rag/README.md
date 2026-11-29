# Hybrid RAG · 从文档建库到带引用的回答

这个项目用产品手册回答具体问题。以「我想用小艺翻译一份 PDF，大小、字数和页数各有什么限制？」为例，系统需要找回**小艺翻译**章节下 **PDF 格式**对应的那一行表格，再从同一行读出三个限制。只检索到同一页、同一张表，甚至相邻一行，都可能答错

## 先看整体 pipeline

建库和查询通过一个已发布的索引版本连接。命令行的 `build` 完成建库，`query` 读取索引回答问题。API 启动后由后台任务建库，再由查询接口调用同一套检索和问答代码

```mermaid
flowchart TD
    F["MD / DOCX / PDF / CSV / XLSX"] --> L["DirectoryLoader 按格式读取"]
    L --> D["Document · 一段正文或一条表格记录"]
    D --> N["Pipeline.split_documents · 按 token 预算生成 TextNode"]
    N --> P["inspect · 预览文本、数量和来源"]
    N --> B["build_index · 复用相同文本的向量，计算缺失向量"]
    B --> I["发布版本 · CURRENT 指向完整索引"]
    I --> V["向量检索 · 按语义相似度排序"]
    I --> K["BM25 · 按分词匹配程度排序"]
    Q["用户问题"] --> V
    Q --> K
    V --> R["hybrid · RRF 按两路名次融合"]
    K --> R
    R --> T["可选重排 → 取前 top_k 个命中"]
    T --> W["对带 window 的正文展开邻节"]
    W --> E["按预算选证据并从 1 开始编号"]
    E --> A["生成回答，校验引用并返回原文位置"]
```

图中展示 `hybrid` 主线。单通道模式直接使用该通道的排序。`inspect` 是预览分支，可以随时单独运行。第一次执行 `build` 会自行解析和切分文件，后续执行时先判断能否复用现有索引。[命令入口](src/main.py) · [建库流程](src/pipeline.py)

| 阅读顺序 | 打开后先找这个函数 | 顺着哪个值读下去 |
| --- | --- | --- |
| 1 | [main.py](src/main.py) 的 `main` | 看 `args.command` 如何把请求交给建库、查询或评估 |
| 2 | [loaders.py](src/loaders.py) 的 `DirectoryLoader.load_data` | 看一个源文件怎样返回多个带 `locator` 的 Document |
| 3 | [pipeline.py](src/pipeline.py) 的 `split_documents`、`build_index` | 跟踪 `doc.id_`、`node.metadata`、`old_meta` 和 `missing` |
| 4 | [retrieval.py](src/retrieval.py) 的 `_rank`、`retrieve` | 看同一个 `node_id` 怎样获得两路名次，何时展开上下文 |
| 5 | [service.py](src/service.py) 的 `query`、`pack_evidence`、`answer` | 跟踪 `hits → selected → citations`，找到回答引用的原文 |
| 6 | [knowledge_base.py](src/knowledge_base.py) 的 `_refresh`、[evaluation.py](src/evaluation.py) 的 `evaluate` | 分别理解后台如何发布新服务，以及怎样衡量检索效果 |

## 准备运行环境

以下命令和 Python 单元的工作目录均为 `01_rag_data_engineering/hybrid_rag`。使用仓库的 Python 3.13 虚拟环境，安装实验依赖。Notebook 选择同一环境作为内核

```bash
source ../../.venv/bin/activate
python -m pip install -r requirements.txt
```

下面的 PDF 示例使用本地课程语料 `data/huawei_xiaoyi/`，题集和查询报告也保存在本地。单独克隆代码后，可给 CLI 指定 `--data-dir` 指向自己的文档目录。本地解析和下面的临时建库练习无需模型密钥。实际调用模型时，在仓库根目录的 `.env` 配置两个独立的角色。例如，阿里百炼负责向量化，DeepSeek 负责生成回答，可使用以下设置。模型名可由相应渠道的环境变量覆盖。[配置模板](../../.env.example) · [配置解析及适配器](src/config.py)

```dotenv
EMBEDDING_PROVIDER=dashscope
DASHSCOPE_EMBEDDING_MODEL=text-embedding-v4
DASHSCOPE_API_KEY=你的百炼密钥
LLM_PROVIDER=deepseek
DEEPSEEK_API_KEY=你的DeepSeek密钥
```

## 跟着一条 PDF 规格读完整流程

下面的 Python 单元可以在同一内核中按顺序执行。前 3 个单元直接读取语料，在临时目录验证建库和复用。后 2 个单元回放一次保存在本机的真实混合查询，方便逐项核对模型用过的证据。要用自己的模型产生这份记录，可运行后面的「从命令行完成一次真实问答」

### Step 1 · 文件怎样变成 Document

```python
from pathlib import Path
from src.config import DATA
from src.pipeline import Pipeline

source = "04_小艺翻译功能介绍.pdf"
locator = "第 3 页 / 表格行 2"
pipeline = Pipeline(DATA)
docs, nodes = pipeline.parse_nodes(chunk_size=512, overlap=64)
doc = next(d for d in docs if (d.metadata["source"], d.metadata["locator"]) == (source, locator))

print(len({d.metadata["source"] for d in docs}), len(docs), len(nodes))
print(doc.text)
```

当前示例语料输出如下。三个数字依次统计来源文件、读取器生成的 Document、实际参与检索的 Node

```text
10 122 131
文档类型：.pdf；大小限制：150M；字数限制：最多50w字；页数限制：最多100页
```

这里已发生第一次结构划分。PDF 读取器按物理页读取，识别出表格后将列名与每一行的值配对，并从普通正文中排除表格区域。因此即使一行脱离表头，仍保留「大小限制」与「页数限制」各自的含义。不同格式使用不同的定位办法

| 源文件 | 一份 Document 通常包含什么 | 原文位置如何表示 |
| --- | --- | --- |
| Markdown | 标题下的连续正文，或内嵌表格的一条记录 | 正文行号范围，或表格起始行加记录序号 |
| DOCX | 标题下的连续段落，或一条表格记录 | 文档块范围，或表格块和表内行号 |
| 文本型 PDF | 页内的章节正文，或一条表格记录 | 物理页码，可附表内行号。无文本层的页需另外做 OCR |
| CSV | 首个非空行为表头，后续每条非空逻辑记录生成一份文档 | `row_number` 是逻辑记录序号，带引号的单元格可跨文本行 |
| XLSX | 每张工作表分别取表头，每个非空数据行生成一份文档 | `sheet` 和 `row_number` 定位到工作表及实际行号 |

### Step 2 · 查看一个节点的正文、来源和 metadata

```python
import json

node = next(n for n in nodes if n.metadata["unit_id"] == doc.id_)
print(node.text)
print(json.dumps(node.metadata, ensure_ascii=False, indent=2))
assert node.ref_doc_id == doc.id_
```

这个节点的 `text` 在规格行前增加了文档名、章节和适用条件。向量检索和 BM25 都能用这些词区分不同产品功能。下面是它的完整 `metadata`

```json
{
  "source": "04_小艺翻译功能介绍.pdf",
  "file_type": ".pdf",
  "title": "小艺翻译功能介绍",
  "section": "使用小艺翻译",
  "locator": "第 3 页 / 表格行 2",
  "kind": "table",
  "source_url": "https://consumer.huawei.com/cn/support/content/zh-cn16054096/",
  "applicability": "适用产品： 手机，平板适用版本： HarmonyOS 5.0及以上",
  "page_number": 3,
  "part": 1,
  "unit_id": "77eaa3628e5609d72e1e28c05d1befae789c398cdc0f705295627b3b11fcdd03"
}
```

- **回查原文**时读 `source` 和 `locator`。前者是相对语料根目录的路径，后者是人能读懂的位置。`source_url` 是读取器从资料中提取的来源链接，缺失时可为空
- **理解适用范围**时读 `title`、`section` 和 `applicability`。本例是小艺翻译，适用产品和系统版本也进入节点文本。其余元数据保留在对象上，框架不会再自动把整份字典拼进用于向量化的正文
- **跟踪切分**时读 `unit_id` 和 `part`。前者指向父 Document，后者从 1 开始。切分器先给标题等前缀留出 token，再按句子边界等规则拆分正文。这行放得下，所以只产生第 1 片。长段落则可产生多个共享 `unit_id`、各自拥有 `node_id` 的片段
- **理解邻节扩展**时看可选的 `window`。同一来源、同一页码条件下，相邻短正文能放入预算时会记录合并后的 `text`、`section`、`locator` 和 `unit_ids`。排序使用原节点，命中后才展开正文，并用 `matched_text`、`matched_locator` 保留原命中。示例中的表格行独立参与检索

### Step 3 · 首次建库和再次建库有什么区别

这个单元使用 LlamaIndex 的 `MockEmbedding` 提供固定的 8 维测试向量，在临时目录实际执行两次 `build_index`。它用来观察写盘与复用；真实语义检索的名次见下一步

```python
from tempfile import TemporaryDirectory
from llama_index.core.embeddings import MockEmbedding

with TemporaryDirectory() as tmp:
    demo = Pipeline(DATA, Path(tmp) / "index")
    model = MockEmbedding(embed_dim=8)
    identity = {"provider": "local-demo", "model": "mock-8d"}
    first = demo.build_index(model, identity)
    second = demo.build_index(model, identity)
    revision_dir, manifest, stored_nodes = demo.read_index_version()
    print(first["status"], first["node_count"], first["reused"])
    print(second["status"], second["embedded"], second["reused"])
    print(first["revision"] == second["revision"] == revision_dir.name)
    print(manifest["spec"], manifest["dimensions"])
```

```text
built 131 0
unchanged 0 131
True
{'parser_version': 3, 'chunk_size': 512, 'overlap': 64, 'tokenizer': 'cl100k_base', 'embedding': {'provider': 'local-demo', 'model': 'mock-8d'}} 8
```

`split_documents` 中的 `meta` 描述**一个节点**。`read_index_version` 中的 `meta` 是**整个索引版本的构建清单**，上面的单元将它命名为 `manifest`。这个清单里，`files` 记录「相对文件路径 → 文件内容 SHA-256」，`spec` 记录解析器版本、切分配置、分词器和向量模型标识，`dimensions` 是向量维度，`node_count` 是节点数。`revision`、`created_at`、`schema_version`、`nodes_digest` 和 `build` 分别记录版本号、创建时间、存储格式版本、节点校验摘要和构建统计

| 再次进入 `build_index` 时看到什么 | 接下来执行什么 |
| --- | --- |
| 首次运行，目录中没有 `CURRENT` | `old_meta = {}`、`old_nodes = []`。读取全部文件，相同节点文本只请求一次向量 |
| `spec` 和 `files` 都与旧版相同 | 直接返回 `unchanged`，`embedded = 0`，版本号保持相同 |
| `spec` 相同，但有文件增删改 | 重新解析当前语料，用完整节点文本的摘要查旧向量，只有 `missing` 中的不同文本需要调用模型。已删除文件的节点随新版本移除 |
| `spec` 变化 | 默认报告配置冲突。显式 `--rebuild` 后从语料全量计算，适用于更换向量模型或切分参数 |

`embedded` 按本次新计算的**不同文本数**计数，`reused` 按复用旧向量的**节点数**计数。文件指纹决定是否需要重新解析，节点文本摘要决定哪些向量可以沿用。构建持有写锁，写入前复查文件指纹，在新版本目录完成 `storage/`、`nodes.json` 和 `manifest.json` 后，才用原子替换更新 `CURRENT`。[构建与发布实现](src/pipeline.py)

### Step 4 · 同一条规格如何进入混合检索前五名

打开已保存的 CLI 查询结果。若本地没有这个运行产物，可先执行下一节的真实问答命令生成它；重新运行得到的名次和回答可能变化

```python
report = json.loads(Path("reports/queries/query_example.json").read_text())
print(report["question"], report["mode"])
for rank, hit in enumerate(report["hits"], 1):
    print(rank, hit["metadata"]["locator"], hit["text"].splitlines()[-1])

pdf_hit = next(h for h in report["hits"]
               if (h["metadata"]["source"], h["metadata"]["locator"]) == (source, locator))
print(pdf_hit["routes"])
print(round(pdf_hit["score"], 6))
```

保存的示例中，前两名是同一张表里的 Excel 和 Word 规格，PDF 规格排第 **3**。看 `routes` 就能算出它为什么得到这个融合分数

| 通道 | 通道内名次 | 原始分数 | 对示例融合分数的贡献 |
| --- | ---: | ---: | ---: |
| `vector` | 7 | 0.660194 | 1 / (60 + 7) |
| `bm25` | 1 | 22.430102 | 1 / (60 + 1) |
| `hybrid` | 最终第 3 | **0.031319** | 两项相加 |

向量通道比较问题向量和节点向量；BM25 用 jieba 对问题和节点分词，按词项匹配打分。RRF（倒数排名融合）按 `node_id` 将同一条记录对齐，再把各通道的名次折算后相加。这解释了为什么向量排名第 7 的记录仍能进入最终前 5。默认先取每路至多 `candidate_k=20` 条候选，最后取 `top_k=5` 条命中

| `mode` | 实际排序顺序 | 最终 `hit.score` |
| --- | --- | --- |
| `vector` | 向量相似度 | 向量通道分数 |
| `bm25` | BM25，保留得分为正的候选 | BM25 分数 |
| `hybrid` | 向量与 BM25 → RRF | RRF 融合分数 |
| `vector_rerank` | 向量候选 → DashScope 重排 | 重排分数 |
| `hybrid_rerank` | 两路召回 → RRF → DashScope 重排 | 重排分数 |

重排模型一起读取问题和候选正文。可对照 `routes["candidate"]["rank"]` 与 `routes["rerank"]["rank"]`，观察某个候选前后移动了多少。模型和接口配置见 [retrieval.py](src/retrieval.py)

### Step 5 · 从回答中的 [3] 回到 PDF 第 3 页

```python
generation = report["generation"]
print(generation["status"], generation["citations"])
print(generation["answer"])
for number in generation["citations"]:
    evidence = generation["evidence"][number - 1]
    print(number, evidence["metadata"]["source"], evidence["metadata"]["locator"])
    print(evidence["text"].splitlines()[-1])
```

```text
answered [3]
小艺翻译支持 PDF 文件，大小限制为 150MB，字数最多 50 万字，页数最多 100 页[3]。
3 04_小艺翻译功能介绍.pdf 第 3 页 / 表格行 2
文档类型：.pdf；大小限制：150M；字数限制：最多50w字；页数限制：最多100页
```

`hits` 是检索返回的片段。`pack_evidence` 按排名遍历，对「来源相同、正文相同」的片段去重，逐条计算编号、位置和全文所占的 token。超过剩余预算的片段会跳过，后面更短的仍有机会入选。`generation.evidence` 保存最终送入提示词的片段，编号从 1 开始。因此 `[3]` 应查 `evidence[2]`；这次恰好定位到物理第 3 页，页码来自 `locator`

模型可返回 `answered`（证据足够）、`clarify`（需要明确用户所指对象）或 `insufficient`（资料不足）。`parse_answer` 校验状态、正文、引用范围和文中编号的一致性，协议有误时允许模型修正一次。要判断引用能否支持每项结论，仍需把回答与上面那行原文逐项核对。[证据打包与回答校验](src/service.py)

## 从命令行完成一次真实问答

在已配置模型的环境中执行下列命令。示例使用独立索引目录 `storage/tutorial_index`。查询结果会写入上面回放单元读取的 JSON；若要保留既有记录，可使用另一个输出路径，并同步修改 Step 4 的读取路径

```bash
python -m src.main inspect --output reports/inspection/tutorial.json
python -m src.main build --index-dir storage/tutorial_index
python -m src.main query --index-dir storage/tutorial_index --mode hybrid \
  --question "我想用小艺翻译一份 PDF，大小、字数和页数各有什么限制？" \
  --output reports/queries/query_example.json
```

`inspect` 可省略。要只看召回和排名，给 `query` 加 `--retrieve-only`。已有索引时，`--mode bm25 --retrieve-only` 可以在本地完成查询。向量查询须使用与建库一致的向量模型配置，重排模式另需百炼重排权限，回答阶段才使用 `LLM_PROVIDER`

## 服务运行与知识库更新

在本目录的两个终端分别启动后端和页面。前端也可以在「检索与回答设置」中单独选择回答模型渠道

```bash
python -m uvicorn api:app --host 127.0.0.1 --port 8516
```

```bash
python -m streamlit run app.py --server.port 8517
```

服务默认从仓库语料目录建库，索引发布到 `storage/knowledge_base`。可用 `HYBRID_RAG_CORPUS` 替换语料路径、`HYBRID_RAG_STORAGE` 替换存储父目录。后台默认每 5 秒比较文件指纹，上传或删除会唤醒检查。切换切分配置或向量渠道时，通过 `PUT /v1/knowledge-base/index-settings` 提交新配置并设置 `rebuild=true`。重建期间已有服务继续响应，失败后状态接口会报告 `state="error"`，`serving` 表示是否仍有可用旧版；首次建库完成前，查询返回 HTTP 503。[更新逻辑](src/knowledge_base.py) · [页面](http://127.0.0.1:8517/) · [API 文档](http://127.0.0.1:8516/docs)

```bash
curl -sS http://127.0.0.1:8516/v1/knowledge-base
curl -sS http://127.0.0.1:8516/v1/queries --json \
  '{"question":"我想用小艺翻译一份 PDF，大小、字数和页数各有什么限制？","mode":"hybrid","generate":false}'
```

HTTP 响应把结果放在 `outputs.hits` 和可选的 `outputs.generation` 中。CLI 输出把 `hits`、`generation` 与 `question`、`revision` 放在同一层。[HTTP 入口](api.py)

## 如何比较检索效果

本地题集 `evaluation/questions.jsonl` 为每道题标注了预期状态和必要证据。下列命令在同一索引、同一题集上比较三种检索方式；加 `--with-answers` 可同时检查回答状态、引用和要点。CLI 会写入按模式汇总的 `summary` 以及逐题的 `results`。[评估实现](src/evaluation.py)

```bash
python -m src.main evaluate --index-dir storage/tutorial_index \
  --modes vector bm25 hybrid --output reports/evaluation/tutorial.json
python -m evaluation.compare_evidence reports/evaluation/tutorial.json
```

读报告时，`metrics.evidence_recall` 表示原始命中覆盖了多少比例的必要证据组，`metrics.all_evidence` 表示是否覆盖全部组，`expanded_metrics` 再用展开邻节后的文本计算一次。`compare_evidence` 则按报告中的实际预算重新打包，检查问题所需的证据最终能否一起进入提示词。这三个位置有助于定位漏答发生在召回、上下文扩展还是预算筛选

## 只有代码时，复现一次最小切分

复制这个独立单元即可观察表格的列名、记录序号和片号。示例在临时目录里创建一份 Markdown 表格，运行结束后目录自动清理

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from src.pipeline import Pipeline

with TemporaryDirectory() as tmp:
    root = Path(tmp)
    (root / "翻译.md").write_text(
        "# 文档翻译\n| 格式 | 页数 |\n| --- | --- |\n| PDF | 100 |\n", encoding="utf-8"
    )
    records, chunks = Pipeline(root).parse_nodes()
    print(records[0].text, chunks[0].metadata["locator"], chunks[0].metadata["part"])
```

输出为 `格式：PDF；页数：100 表格起始行 2 / 记录 2 1`。三个值分别是读取器提取的正文、原文位置和节点在父 Document 内的片号
