# HotpotQA 双跳问答语料

本子集取自 HotpotQA 英文开发集的 `distractor / validation`。从前 300 条记录中人工选取 32 道 `bridge` 类问题，保留每题的两篇支持条目和八篇随题干扰条目。合并后共有 320 个不同标题、80 个标注支持句。四道先前用于讲解的题标记为 `demo`，其余 28 道标记为 `new`。这是用于观察检索行为的定向抽样。

| 路径 | 内容与用途 |
| --- | --- |
| `corpus/` | 唯一的索引输入目录。每篇 Markdown 是原数据的一段 Wikipedia 节选。首行为条目标题，空一行后每个原句占一行，去除句首和句尾空白。 |
| `titles.json` | 文件名到原条目标题的映射。保留标题的原始拼写，文件名对路径分隔符等字符作替换。 |
| `evaluation.jsonl` | 每行一道原题，含开发集 ID、镜像零基行号、分组、英文原题、标准答案和逐句出处。`sentence_index` 是原条目内从 0 开始的句子下标。 |

所有题均在完整的 320 篇语料中检索。检索和建图均不使用题目与候选文章的对应关系。文章正文描述的是数据集采集时的情况。

数据与标注来自 Yang、Qi、Zhang 等人的 *HotpotQA: A Dataset for Diverse, Explainable Multi-hop Question Answering*（EMNLP 2018）。本子集及其上述排版调整沿用 CC BY-SA 4.0 许可。[项目与原始开发集](https://hotpotqa.github.io/) · [数据镜像](https://huggingface.co/datasets/hotpotqa/hotpot_qa) · [许可条款](https://creativecommons.org/licenses/by-sa/4.0/)
