# Graph RAG · 从一个场馆找到城市，再回答城市的昵称

给系统一道需要查两篇文章的题：「Darling's Waterfront Pavilion 所在城市的昵称是什么？」场馆文章写了地点 *Bangor, Maine*，城市文章才给出昵称 *Queen City*。这个项目让两组从**同一份混合检索排名**出发，各自最多选择 5 个片段回答同一问题，从而可以逐题查看沿文章关系补充证据的效果

## 先读整体 pipeline

```mermaid
flowchart TD
    D["语料目录"] --> N["按格式读成 Document，再切成带来源的 TextNode"]
    N --> I["build_index · 发布文本索引"]
    I --> M["用文章标题和唯一别名定位原句中的提及"]
    M --> G["模型判断关系，保存带原句出处的有向边"]
    I --> R["问题 → 向量与 BM25 → RRF 融合前 20"]
    R --> H["混合组 · 取前 5"]
    R --> S["图组 · 保留前 2 个种子"]
    G --> S
    S --> T["沿一层关系补至多 2 个新来源，按原排名补足 5 个"]
    H --> A["分别打包、编号并生成答案"]
    T --> A
    A --> E["分别核对答案、上下文和实际引用"]
```

先看 [main.py](src/main.py) 的 `main` 了解命令入口，再读 [service.py](src/service.py) 的 `GraphQAService.from_corpus` 和 `query`。前者把索引、图和模型组装成一份可查询服务，后者明确写出两组在哪一步分开。然后跟进 [pipeline.py](src/pipeline.py) 的 `build_index`、[retrieval.py](src/retrieval.py) 的 `HybridRetriever.retrieve`，最后重点读 [graph.py](src/graph.py) 的 `candidate_mentions → extract_batch → GraphRetriever.retrieve`

| 对象 | 在本项目中代表什么 | 哪个变量可以追踪它 |
| --- | --- | --- |
| Document | 读取器从文件中提取的一段正文或一条表格记录 | `doc.id_` |
| TextNode | 按 token 预算切分后参与检索的文本片段 | `node.node_id` 标识片段，`node.metadata["unit_id"]` 指回 Document |
| 顶点 | 一篇来源文章，同一文件的多个节点属于同一顶点 | `node.metadata["source"]` 与 `graph["vertices"]` 使用同一种相对路径 |
| 提及与边 | 原句中命中另一篇文章的标题或别名，形成提及；模型判断有原文依据时才保留关系边 | `mention["quote"]` 是候选原句，`edge["predicate"]` 是关系短语 |
| 路径与引用 | 路径说明从哪个种子找到新片段，引用指向交给回答模型的编号原文 | `outputs["graph"]["paths"]` 与同组的 `generation["citations"]` |

## 运行环境与入口

以下命令和 Python 单元均以 `01_rag_data_engineering/graph_rag` 为工作目录。使用仓库 Python 3.13 虚拟环境，模型配置放在仓库根目录的 `.env`。例如设置 `EMBEDDING_PROVIDER=dashscope`、`LLM_PROVIDER=deepseek`，并分别提供 `DASHSCOPE_API_KEY` 与 `DEEPSEEK_API_KEY`。前者用于文本和问题向量化，后者负责候选关系判定与短答案生成。[配置模板](../../.env.example) · [模型适配器](src/config.py)

```bash
source ../../.venv/bin/activate
python -m pip install -r requirements.txt
python -m src.main --question "What is the nickname of the city where Darling's Waterfront Pavilion is located?"
```

这一个命令会准备索引和图、执行两组问答，并将结果打印为 JSON。默认从仓库的 `data/hotpotqa_bridge_32/corpus/` 读取语料。Markdown、DOCX、文本型 PDF、CSV 和 XLSX 均有对应读取器。文本索引保存在 `storage/hybrid_index/`，文章关系保存在 `storage/graph.json`。[读取器与原文定位](src/loaders.py)

## 逐步复查一条完整的两跳查询

下面使用本地 HotpotQA 示例和已有的 `reports/comparison.json`。有这些实验产物时，按顺序运行单元即可复查，无需再次调用模型。完整克隆仓库后即可使用随附的语料、索引和报告。要用自己的模型重新生成报告，运行 `python -m src.main --workers 3`。单题模式只打印当次输出。下列数字来自已有报告，另一次建库或模型回答可能产生不同结果

### Step 1 · 找到种子节点，看清 metadata 和索引版本

```python
import json
from src.config import DATA, GRAPH, INDEX, REPORT
from src.pipeline import read_index_version

case_id = "5a8b63fa55429950cd6afcd7"
report = json.loads(REPORT.read_text())
case = next(row for row in report["rows"] if row["id"] == case_id)
outputs = case["outputs"]
path = outputs["graph"]["paths"][0]
revision, manifest, nodes = read_index_version(INDEX)
graph = json.loads(GRAPH.read_text())
assert report["settings"]["index_revision"] == graph["revision"] == manifest["revision"]
assert report["settings"]["graph_signature"] == graph["signature"]
by_id = {n.node_id: n for n in nodes}
seed = by_id[path["seed"]]
print(json.dumps(seed.metadata, ensure_ascii=False, indent=2))
```

```json
{
  "source": "Darling's Waterfront Pavilion.md",
  "file_type": ".md",
  "title": "Darling's Waterfront Pavilion",
  "section": "Darling's Waterfront Pavilion",
  "locator": "行 2-5",
  "kind": "text",
  "source_url": "",
  "applicability": "",
  "part": 1,
  "unit_id": "bd4e6fe9a3e0f175df1c3bcc122a1dfba509aaadc88287b4967765372b5271cc"
}
```

`metadata` 描述这个节点。读取器给出 `source`、`section`、`locator` 等出处，切分器加上父记录 `unit_id` 和从 1 开始的片号 `part`。如短正文共享局部窗口，命中后才展开相邻正文。这里的 `manifest` 是 `read_index_version` 内部名为 `meta` 的另一份字典，描述整个文本索引。`files` 保存各源文件的内容摘要，`spec` 包含切分参数和向量模型身份，`revision` 与 `CURRENT` 中记录的版本一致

首次建库会解析文件并为不同节点文本计算向量。文件指纹和配置都相同就沿用整版索引；配置相同而文件变化时，会重新解析语料，按节点全文摘要复用旧向量。图缓存另有 `signature`，由文本版本、关系模型身份、提示词与别名规则版本共同决定。这让新增文章有机会成为旧文章里某次提及的目标。[文本索引构建](src/pipeline.py) · [图缓存与建图](src/graph.py)

### Step 2 · 从原句中的一个地名得到一条有方向的边

```python
from src.graph import candidate_mentions

mentions = candidate_mentions(nodes, DATA / "corpus")
edge = path["edge"]
mention = next(m for m in mentions if
               (m["node_id"], m["target"], m["sentence"]) ==
               (edge["node_id"], edge["target"], edge["sentence"]))
print(mention["source"], "→", mention["target"])
print(mention["sentence"], mention["quote"])
print(edge["predicate"])
```

```text
Darling's Waterfront Pavilion.md → Bangor, Maine.md
0 The Darling's Waterfront Pavilion (originally known as the Bangor Waterfront Pavilion) is an open-air amphitheater located within the Waterfront Park in Bangor, Maine.
is located in
```

`candidate_mentions` 先找能唯一对应某篇文章的标题或别名，再要求原句能在具体索引节点中找到。`extract_batch` 把候选原句、前一句、起点和目标交给模型，模型为每个候选编号返回关系短语或 `null`。程序把通过校验的短语与本地原句重新结合。本例 `edge.node_id` 指向**场馆文章中陈述地点的片段**，`sentence=0` 是去掉文章标题后的零基行下标，HotpotQA 的文章按句保存。最终图含 320 个文章顶点和 98 条边，建图时共找到 122 处候选提及

### Step 3 · 亲自重放图遍历，看排名第 9 的城市怎样来到第 3

这个单元用归档中的融合排名还原同一批种子，实际调用 `GraphRetriever.retrieve`。这道题使用的场馆和城市节点都是独立正文片段

```python
from src.graph import GraphRetriever
from src.retrieval import RetrievalHit

pool = [RetrievalHit(by_id[h["node_id"]], h["score"], h["routes"])
        for h in outputs["hybrid"]["candidate_pool"]]
hits, paths = GraphRetriever(graph, nodes).retrieve(case["question"], pool)
target_id = path["target_node"]
print("城市在融合池的名次", next(i for i, h in enumerate(pool, 1) if h.node.node_id == target_id))
print("城市在图组的名次", next(i for i, h in enumerate(hits, 1) if h.node.node_id == target_id))
print(paths[0]["seed_source"], "→", paths[0]["target"])
```

```text
城市在融合池的名次 9
城市在图组的名次 3
Darling's Waterfront Pavilion.md → Bangor, Maine.md
```

两组共享同一批向量和 BM25 的 RRF 融合候选，默认至多 20 个。混合组截取前 5 个，城市排第 9，因此落在回答上下文之外。图组保留前两个种子，在邻接表中沿正向或反向查找一层。正向查找要求种子含有关系原句，反向查找则取回包含原句的节点。邻居优先级依次看问题与「关系原句＋谓词」的重合词数、目标片段在候选池的名次、种子名次。至多选两个不同的新来源，余下位置按原混合顺序补足

注意 `paths[0]["target_node"]` 是**此次遍历选中的目标片段**，`paths[0]["edge"]["node_id"]` 是**存放关系原句的片段**。反向走一条边时，`seed_source → target` 展示遍历方向，而 `edge.source → edge.target` 始终保留原文陈述方向

### Step 4 · 检查两条证据怎样共同支持答案

```python
for mode in ("hybrid", "graph"):
    group = outputs[mode]
    answer = group["generation"]
    print(mode, answer["answer"], answer["citations"])
    for number in answer["citations"]:
        block = group["evidence"][number - 1]
        print(number, block["title"], block["locator"])
```

归档中混合组返回 `noanswer`、引用为空；图组返回 **Queen City**、引用 **[1, 3]**。第 1 条证据是场馆文章，确认场馆位于 Bangor；第 3 条证据是城市文章，其中写出了昵称。图路径用于说明这篇文章如何被找到，回答模型收到的是两组各自的编号原文

每组最多选择 5 个命中，再按 4096 token 的预算打包。相同来源的重复正文只算一次，超出剩余预算的片段会跳过，编号由实际入选顺序决定。若同一题两组打包后的证据完全相同，服务复用该题已有回答，并记录 `generation_reused`。[证据选择与引用检查](src/service.py)

### Step 5 · 分开评估「找到原句」和「回答正确」

```python
for mode in ("hybrid", "graph"):
    score = outputs[mode]["score"]
    print(mode, "证据完整", score["all_facts"], "引用完整", score["cited_all"], "EM", score["em"])
```

`all_facts` 检查每个标注原句是否完整出现在正确文章的入选片段内，`cited_all` 进一步只看被引用的片段，`em` 比较规范化后的短答案。一个反例是球队主场座席数问题：图组找到了场馆文章，也引用了两篇正确条目，却回答了总容量 `4,000`，标注答案是座席数 `3,677 seated`。已有 32 题报告中，混合组和图组分别有 17 和 27 题找齐标注原句，答案完全匹配的题数分别为 13 和 18。[逐题评分实现](src/evaluation.py)

## 运行评估、服务和测试

```bash
python -m src.main --workers 3
python -m src.main --inspect 5a8b63fa55429950cd6afcd7
python -m unittest discover -s tests -v
```

第一条读取本地 `data/hotpotqa_bridge_32/evaluation.jsonl`，在每题两组回答都产生后才使用标注评分，将整份报告写入 `reports/comparison.json`。第二条离线复查一道题。测试用临时语料和替代模型检验关系方向、原句锚点、评分和热更新。[图检索测试](tests/test_graph.py) · [服务测试](tests/test_api.py)

从本目录在两个终端分别启动后端和页面。页面可上传文档、对照两组证据并查看已保存的评估

```bash
python -m uvicorn api:app --host 127.0.0.1 --port 8519
```

```bash
python -m streamlit run app.py --server.port 8518
```

```bash
curl -sS http://127.0.0.1:8519/v1/knowledge-base
curl -sS http://127.0.0.1:8519/v1/queries --json \
  '{"question":"What is the nickname of the city where Darling\u0027s Waterfront Pavilion is located?"}'
```

API 从 `GRAPH_RAG_CORPUS` 和 `GRAPH_RAG_STORAGE` 读取可选目录设置，默认每 5 秒检查一次文件指纹，上传或删除会唤醒检查。文本索引和图均就绪、且源文件指纹复核通过后，后台才替换可查询服务。若新版文本已经写盘而关系抽取失败，状态接口报告 `state="error"`；当 `serving=true` 时，查询仍可使用上一版文本和图。没有可用版本时查询返回 HTTP 503。HTTP 查询结果位于 `outputs.hybrid` 和 `outputs.graph`，CLI 单题输出直接以 `hybrid`、`graph` 为键。[后台更新实现](src/knowledge_base.py) · [本地问答页面](http://127.0.0.1:8518/) · [API 文档](http://127.0.0.1:8519/docs)

## 只有代码时，复现一次最小的跨文章提及

这个独立单元在临时目录放入两篇短文，实际运行文件解析和候选提及发现。它能帮助区分「在原文定位到另一个标题」和后续「调用模型判定两者关系」这两个阶段

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from src.pipeline import parse_nodes
from src.graph import candidate_mentions

with TemporaryDirectory() as tmp:
    root = Path(tmp)
    (root / "Harbor Arena.md").write_text("# Harbor Arena\n\nHarbor Arena is in Bay City.", encoding="utf-8")
    (root / "Bay City.md").write_text("# Bay City\n\nThe city is nicknamed Pearl.", encoding="utf-8")
    _, chunks = parse_nodes(root, chunk_size=512, overlap=64)
    m, = candidate_mentions(chunks, root)
    print(m["source"], "→", m["target"], m["sentence"], m["quote"])
```

输出为 `Harbor Arena.md → Bay City.md 0 Harbor Arena is in Bay City.`。此时已有两篇文章、原句位置和节点 ID；只有后续关系抽取接受这一提及时，它才会进入图的 `edges`
