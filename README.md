# AI_Engineering

使用 LlamaIndex 实现文档问答、混合检索与实体图检索。

## 本地开发环境

当前使用 Python 3.13。首次使用时创建并激活虚拟环境：

```bash
python3 -m venv .venv
source .venv/bin/activate
```

退出虚拟环境：

```bash
deactivate
```

虚拟环境、缓存和本地环境变量文件已通过 `.gitignore` 排除。

## 学习模块

- [01：LlamaIndex 基础 RAG 与自定义 Loader](01_rag_data_engineering/rag_demo/README.md)

模型配置统一放在项目根目录 `.env`，支持 OpenAI、GLM、DeepSeek 和 DashScope。
`.env.example` 是不包含真实 Key 的配置模板；首次克隆项目时可复制为 `.env` 后自行填写。

| 实验 | 页面 | REST API |
| --- | --- | --- |
| [HybridRAG](01_rag_data_engineering/hybrid_rag/README.md) | [文档问答与 Rerank](http://127.0.0.1:8517/) | [接口文档](http://127.0.0.1:8516/docs) |
| [GraphRAG](01_rag_data_engineering/graph_rag/README.md) | [多跳问答与图路径](http://127.0.0.1:8518/) | [接口文档](http://127.0.0.1:8519/docs) |

两个实验均以 `app.py` 提供 Streamlit 页面、`api.py` 提供 FastAPI 接口、`src/` 实现检索与评估。每个实验都包含自己的依赖清单、知识库监听、文档读取与页面组件。可单独复制任一实验目录，按其 README 安装依赖并启动。仓库内使用根目录的 `.env` 和 `data/`；单独运行时，两者都放在该实验目录下。

## 本地文件

原始语料放在根目录 `data/`，课程参考代码放在 `references/week03代码合集/`。知识库版本和评估输出分别写在实验的 `storage/` 与 `reports/` 下。这些目录和本地评估题集均由 Git 忽略。新检出项目可从“知识库管理”导入自己的文件。
