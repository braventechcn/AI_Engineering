# HotpotQA 双跳检索样本

来源为 Yang 等人发布的 [HotpotQA](https://hotpotqa.github.io/)，使用 [hotpotqa/hotpot_qa](https://huggingface.co/datasets/hotpotqa/hotpot_qa) 的 distractor 配置、validation 切分。数据按 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) 分发。本子集及其重新排版沿用该许可。文本为数据集随附的英文维基百科节选，描述对应数据集采集时的情况。

索引输入目录为 corpus/。四道原题的支持条目及随题提供的全部干扰条目按标题合并，保留原段落句序。每个 Markdown 文件以条目标题开头，每个源句占一行，去除了句首、句尾空白。

评估文件 evaluation.jsonl 保留原题 ID、英文问题、标准答案与原始 supporting facts。sentence_index 是原条目中从 0 开始的句子下标。运行检索时只传 question，所有问题均面向整个 corpus/。
