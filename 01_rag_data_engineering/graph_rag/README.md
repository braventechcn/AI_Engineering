# GraphRAG · 多跳文档问答

基于文章间的实体关系回答多跳问题。一次请求同时返回混合检索和图检索结果，可以查看图遍历补回了哪篇文章，以及回答最终引用了哪些原文。

## 架构

- **文档与索引**　`DirectoryLoader.load_data()` 读取 Markdown、DOCX、文本型 PDF、CSV 和 XLSX。建图时以文章为顶点，从正文中识别其他文章的标题或别名，并根据原句抽取有方向的关系。每条边保留来源片段和关系原句。[加载器](src/loaders.py) · [图构建与遍历](src/graph.py)
- **混合检索与图扩展**　两组从同一批向量和 BM25 融合候选出发。混合组取前 5 个片段。图组从前 2 个片段沿关系边查找一层邻居，最多引入 2 个相邻条目，再按原排名补足。[混合检索](src/retrieval.py) · [图检索](src/graph.py)
- **问答服务**　Streamlit 页面通过 FastAPI 调用 `GraphQAService.query()`。两组使用同一提示词和证据预算，模型根据编号原文生成答案。图路径单独随结果返回，便于核对跨文档检索的依据。[问答流程](src/service.py) · [HTTP 路由](api.py)

## 启动

在本目录使用 Python 3.13 虚拟环境。参照仓库根目录的模板配置 `.env` 中的 `EMBEDDING_PROVIDER`、`LLM_PROVIDER` 及对应凭据。前者用于片段和问题向量化，后者用于关系抽取和答案生成。[配置模板](../../.env.example)

安装依赖后，在两个终端使用同一虚拟环境分别启动 API 和页面。

```bash
python -m pip install -r requirements.txt
python -m uvicorn api:app --host 127.0.0.1 --port 8519  # 终端一
python -m streamlit run app.py                          # 终端二
```

默认语料目录为仓库根目录下的 `data/hotpotqa_bridge_32/corpus/`，也可设置 `GRAPH_RAG_CORPUS` 或从页面上传文档。单独复制本服务时，默认从服务目录读取 `.env` 和 `data/`。[问答页面](http://127.0.0.1:8518/) · [API 文档](http://127.0.0.1:8519/docs)

## 热更新

`KnowledgeBase` 默认每 5 秒检查文件内容指纹，API 上传或删除文档后会立即安排检查。语料变更时，后台先更新文本索引，再根据新版文章重新构建关系图，以发现旧文章指向新条目的关系。[更新逻辑](src/knowledge_base.py)

文本索引和图均就绪后才一起发布。若文本索引已写入磁盘但关系抽取失败，查询继续使用旧版文本和旧图。`GET /v1/knowledge-base` 此时返回 `state="error"`，已有版本仍可查询时，`serving` 为 `true`。后台会自动重试。空库查询返回 HTTP 503。

## 验证

在本目录运行 `python -m unittest discover -s tests -v`。测试覆盖正反向关系遍历、路径的原文出处，以及关系抽取失败时旧答案和旧图路径能否继续返回。[图检索测试](tests/test_graph.py) · [热更新测试](tests/test_api.py)

加载 HotpotQA 语料后，可查询球队主场的容量。在 `outputs.graph.paths` 中核对球队条目到场馆条目的关系及其 `edge.quote`，再按 `generation.citations` 的编号查看同组 `evidence` 中的原文。引用编号从 1 开始。

```bash
curl -sS http://127.0.0.1:8519/v1/queries --json \
  '{"question":"The arena where the Lewiston Maineiacs played their home games can seat how many people?"}'
```
