# HybridRAG · 文档检索与问答

基于 LlamaIndex 的多格式文档问答服务，支持向量检索、BM25、混合检索和可选重排（Rerank）。回答保留片段引用，可追溯到原文的章节、页码或表格行。

## 架构

- **文档与索引**　`DirectoryLoader.load_data()` 按格式分发给 Markdown、DOCX、文本型 PDF、CSV 和 XLSX 加载器。`pipeline.py` 将文档切为带来源信息的片段，构建持久化向量索引。[加载器](src/loaders.py) · [索引构建](src/pipeline.py)
- **检索与重排**　`HybridRetriever` 使用倒数排名融合（RRF）合并向量和 BM25 结果。`vector_rerank` 重排向量候选，`hybrid_rerank` 重排融合候选，两种模式均由 `DashScopeReranker` 从至多 `candidate_k` 个片段中选出 `top_k` 个。[检索实现](src/retrieval.py)
- **问答服务**　Streamlit 页面通过 FastAPI 调用 `HybridQAService.query()`。服务按上下文预算选择片段，为实际送入模型的证据编号，并校验回答中的引用。[问答流程](src/service.py) · [HTTP 路由](api.py)

## 启动

在本目录使用 Python 3.13 虚拟环境。参照仓库根目录的模板配置 `.env` 中的 `EMBEDDING_PROVIDER`、`LLM_PROVIDER` 及对应凭据。启用 Rerank 还需配置 `DASHSCOPE_API_KEY` 和百炼控制台提供的 `DASHSCOPE_BASE_URL`。[配置模板](../../.env.example)

安装依赖后，在两个终端使用同一虚拟环境分别启动 API 和页面。

```bash
python -m pip install -r requirements.txt
python -m uvicorn api:app --host 127.0.0.1 --port 8516  # 终端一
python -m streamlit run app.py                          # 终端二
```

默认语料目录为仓库根目录下的 `data/huawei_xiaoyi/`，也可设置 `HYBRID_RAG_CORPUS` 或从页面上传文档。单独复制本服务时，默认从服务目录读取 `.env` 和 `data/`。[问答页面](http://127.0.0.1:8517/) · [API 文档](http://127.0.0.1:8516/docs)

## 热更新

`KnowledgeBase` 默认每 5 秒检查文件内容指纹，API 上传或删除文档后会立即安排检查。配置兼容时，重建会复用未变化片段的向量。修改切分参数或更换向量渠道时，通过 `PUT /v1/knowledge-base/index-settings` 提交新配置并设置 `rebuild=true`。[更新逻辑](src/knowledge_base.py)

新索引就绪后才接收查询，进行中的查询继续使用原版本。若重建失败，`GET /v1/knowledge-base` 返回 `state="error"`。已有版本仍可查询时，`serving` 为 `true`。后台会自动重试。空库查询返回 HTTP 503。

## 验证

在本目录运行 `python -m unittest discover -s tests -v`。测试覆盖重排名次、证据引用，以及配置重建失败后旧版本继续服务和自动恢复。[热更新测试](tests/test_api.py)

加载小艺文档后，可用同一问题分别请求 `hybrid_rerank` 和 `hybrid`。在重排结果的 `outputs.hits[].routes` 中对比 `candidate.rank` 和 `rerank.rank`。`generate=false` 只返回检索结果。

```bash
curl -sS http://127.0.0.1:8516/v1/queries --json \
  '{"question":"小艺文档助理可以上传多大的 PDF？","mode":"hybrid_rerank","generate":false}'
```
