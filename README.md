# AI Engineering

AI 应用工程实践仓库，按主题组织代码与文档。当前收录检索增强生成（RAG）相关模块，后续将逐步扩展到其他工程主题。

## 数据工程与知识增强

| 模块 | 用途 |
| --- | --- |
| [rag_demo](01_rag_data_engineering/rag_demo/README.md) | 使用 LlamaIndex 实现基础文档问答，展示如何自定义加载器、切分文档、检索片段并生成有据可查的回答。 |
| [hybrid_rag](01_rag_data_engineering/hybrid_rag/README.md) | 面向多格式文档的知识库问答。融合向量检索与 BM25，支持可选重排（Rerank）和索引自动更新。 |
| [graph_rag](01_rag_data_engineering/graph_rag/README.md) | 面向跨文档多跳问题，沿实体关系查找补充证据，并展示图路径、引用原文和混合检索的对照结果。 |

## 多智能体游戏

[LangGraph 狼人杀](Werewolf_Game/README.md) 用状态图组织牌局。[AutoGen 狼人杀](Werewolf_Game_AutoGen/README.md) 用定向消息协调主持人与玩家。两版均支持可选的预言家、女巫、猎人和交互式回放牌桌。

各模块的 README 提供环境配置、启动方式和使用示例。
