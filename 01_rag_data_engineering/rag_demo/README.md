# 使用 LlamaIndex 实现 RAG

检索增强生成（Retrieval-Augmented Generation，RAG）通过检索外部知识，为大语言模型提供回答问题所需的上下文。

一个基本的 RAG 系统包含文档加载、文本切片、向量索引、相关内容检索和答案生成五个环节。

本模块使用 LlamaIndex 实现基于本地文档的问答，支持自定义文档加载器、可配置的切分策略，以及独立选择的 Embedding 模型和生成模型。问答结果同时展示检索片段与来源，便于分析检索质量和核对回答依据。

## 工作流程

RAG 可以分为索引构建和查询两个阶段。

- **索引构建**：读取原始资料，转换为 Document，切分为 Node，再通过 Embedding 模型生成向量并写入索引。
- **查询**：将问题转换为向量，检索相关 Node，将检索结果与问题一起交给生成模型，输出回答。

```mermaid
flowchart LR
    A[原始文档] --> B[Loader: Document]
    B --> C[Splitter: Node]
    C --> D[Embedding]
    D --> E[向量索引]
    Q[用户问题] --> QE[Embedding]
    QE --> R[Top K 检索]
    E --> R
    R --> P[参考片段与问题]
    P --> L[LLM 生成回答]
```

[rag_demo.py](rag_demo.py) 中的实现与上述流程对应：

| 阶段 | 代码入口 | 作用 |
| --- | --- | --- |
| 加载 | `load_documents()` | 将本地文件转换为 Document，并保留来源信息 |
| 切分 | `split_documents()` | 按 token 预算将 Document 转换为 Node |
| 建库 | `VectorStoreIndex(nodes, embed_model=...)` | 生成节点向量并构建内存索引 |
| 检索 | `retriever.retrieve(question)` | 对问题向量化，返回相关节点及相似度 |
| 上下文组织 | `format_evidence()` | 为检索片段添加编号与来源 |
| 生成 | `answer_question()` | 将参考片段和问题发送给 LLM |

LlamaIndex 也提供 `index.as_query_engine().query()` 来组合检索与生成。本模块分别调用这两个阶段，以便单独检查检索结果。模型通过参数显式传入，避免依赖全局 `Settings` 的隐式配置。

## 快速开始

### 安装依赖

以下命令均在项目根目录执行。当前依赖已在 Python 3.13 环境下验证。

```bash
# 尚未创建虚拟环境时执行
python3 -m venv .venv

source .venv/bin/activate
python -m pip install -r 01_rag_data_engineering/rag_demo/requirements.txt
```

### 预览文档与切片

```bash
python 01_rag_data_engineering/rag_demo/rag_demo.py --inspect
```

预览模式展示节点正文、元数据和来源 Document ID，不需要 API Key，也不调用生成或向量模型服务。选择 OCR Reader 时会执行本地 OCR 推理。依赖安装需要网络；tokenizer 首次使用时可能下载词表缓存。

示例默认读取项目根目录下的[公司员工休假福利管理制度.txt](../../data/公司员工休假福利管理制度.txt)。可用 `--data-dir` 指定其他语料目录。

```bash
python 01_rag_data_engineering/rag_demo/rag_demo.py --inspect --data-dir /path/to/documents
```

传入目录时递归读取 `.txt`、`.md` 文件；OCR 模式额外支持 PNG、JPEG、BMP 和 PDF，排除隐藏路径和符号链接文件。示例制度仅用于文档问答演示，其内容不代表实际适用的政策。

### 配置模型

配置文件位于项目根目录。首次使用时，如果 `.env` 尚不存在，可从模板创建：

```bash
cp -n .env.example .env
```

在 `.env` 中设置生成模型渠道、向量模型渠道和对应的 API Key。例如使用 DashScope：

```dotenv
LLM_PROVIDER=dashscope
EMBEDDING_PROVIDER=dashscope

DASHSCOPE_API_KEY=your_api_key
DASHSCOPE_BASE_URL=https://{WorkspaceId}.cn-beijing.maas.aliyuncs.com/compatible-mode/v1
DASHSCOPE_MODEL=qwen-plus
DASHSCOPE_EMBEDDING_MODEL=text-embedding-v4
```

将 `your_api_key` 和包含 `{WorkspaceId}` 的地址替换为控制台提供的实际值。程序固定读取项目根目录的 `.env`；进程中已设置的同名环境变量优先。真实密钥仅存入本地 `.env`，该文件已被 Git 忽略；[.env.example](../../.env.example) 仅保留配置模板。

### 执行检索与问答

```bash
# 仅执行向量化和检索
python 01_rag_data_engineering/rag_demo/rag_demo.py --retrieve-only \
  --question "怎么休事假？"

# 执行完整 RAG 流程
python 01_rag_data_engineering/rag_demo/rag_demo.py \
  --question "怎么休事假？需要提前多久申请？"
```

检索模式输出相关片段、来源和相似度；完整模式进一步生成回答，并要求模型使用 `[1]` 等编号引用参考片段。

这两种模式会请求所选模型服务，可能产生调用费用。文档切片发送至 Embedding 服务，检索片段和问题发送至生成模型服务。当前实现使用内存索引，每次运行重新向量化。

## 模型与渠道配置

Embedding 模型将文本映射为向量，用于相似度检索；生成模型根据问题和参考资料组织回答。两者可独立配置，也可以来自不同服务商。

| 渠道值 | API Key 变量 | 默认生成模型 | 默认 Embedding 模型 |
| --- | --- | --- | --- |
| `openai` | `OPENAI_API_KEY` | `gpt-4.1-mini` | `text-embedding-3-small` |
| `glm` | `GLM_API_KEY` | `glm-5.3` | `embedding-3` |
| `deepseek` | `DEEPSEEK_API_KEY` | `deepseek-flash` | 未接入 |
| `dashscope` | `DASHSCOPE_API_KEY` | `qwen-plus` | `text-embedding-v4` |

通过相应的 `*_MODEL`、`*_EMBEDDING_MODEL` 和 `*_BASE_URL` 覆盖默认配置。模型名称及可用权限以服务商控制台为准。接口兼容不意味着各服务商支持完全相同的参数和能力。

例如，使用 DeepSeek 生成回答、GLM 提供向量化：

```dotenv
LLM_PROVIDER=deepseek
EMBEDDING_PROVIDER=glm
```

此组合需要配置 `DEEPSEEK_API_KEY` 和 `GLM_API_KEY`。仅检索模式不需要生成模型的 Key。

### Base URL

本模块通过 `OpenAILike` 和 `OpenAILikeEmbedding` 使用 OpenAI 兼容接口。Base URL 不需要附加 `/chat/completions` 或 `/embeddings`，SDK 会自动补充相应路径。

- **DashScope**：可将业务空间的 OpenAI 兼容地址写入 `DASHSCOPE_BASE_URL`，格式如 `https://{WorkspaceId}.cn-beijing.maas.aliyuncs.com/compatible-mode/v1`。不要使用 Anthropic 协议的 `/apps/anthropic` 地址。专属地址需与所属业务空间、地域和计费方案对应的 Key 配套使用。模板与代码保留共享地址作为默认值，本地配置可覆盖。
- **GLM**：默认使用国内智谱通用接口 `https://open.bigmodel.cn/api/paas/v4/`，不能将 Coding Plan 专用接口用于通用向量化调用。

DashScope 的生成调用显式关闭 `thinking`，采用非流式输出。服务地址与权限规则参见文末官方文档。

## 文档、节点与切分策略

### Document 与 Node

`Document` 表达一个业务文档单元，包含正文、元数据和文档 ID。它可以对应整个文件，也可以对应章节、页面或数据库记录。

`Node` 是切分后的检索单元。切分器会继承 Document 的元数据，并通过来源关系关联原文档。向量索引需要保留节点正文和来源信息，才能在检索后组织上下文并提供可核对的依据。

### 加载器选择

| 参数 | 实现 | 适用场景 |
| --- | --- | --- |
| `--reader simple` | `SimpleDirectoryReader` | 使用通用文件读取规则 |
| `--reader policy` | `PolicyReader`，默认值 | 按 Markdown 风格标题提取章节和层级 |
| `--reader ocr` | `PaddleOCRReader` + `PolicyReader` | 图片/PDF 使用 OCR，txt/md 按标题解析 |

```bash
python 01_rag_data_engineering/rag_demo/rag_demo.py --inspect --reader simple
python 01_rag_data_engineering/rag_demo/rag_demo.py --inspect --reader policy
```

### 切分参数

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--splitter` | `sentence` | 可选 `sentence` 或 `token` |
| `--chunk-size` | `512` | 每个片段的 token 预算，允许范围为 64～2048 |
| `--overlap` | `64` | 相邻片段的目标重叠量，必须小于 `chunk-size` |
| `--top-k` | `3` | 检索返回的节点数量，允许范围为 1～10 |

`SentenceSplitter` 优先保留句子和段落边界，超长内容仍会进一步拆分；`TokenTextSplitter` 主要按 token 预算切分。

```bash
python 01_rag_data_engineering/rag_demo/rag_demo.py --inspect \
  --reader simple --splitter sentence --chunk-size 256 --overlap 32
```

切分与检索需要关注以下约束：

- **token 不等于字符数**：`chunk_size=512` 不代表 512 个汉字。切分器使用的 tokenizer 与服务商计费 tokenizer 也可能不同。
- **上下文完整性**：片段过小可能割裂规则和例外，过大可能引入无关信息。重叠可以减轻边界信息丢失，但会增加存储和模型输入；句子切分的实际重叠可能少于设置值，且不会跨 Document 重叠。
- **元数据预算**：参与向量化的元数据也会占用输入预算。`PolicyReader` 将标题路径放入正文，来源和行号保留用于追溯，不参与向量化。
- **向量空间一致性**：建库与查询必须使用兼容的 Embedding 模型和维度配置。不同模型即使输出维度相同，也不能直接混用。持久化索引后更换 Embedding 模型通常需要重建索引；仅更换生成模型通常不需要。
- **检索数量与质量**：Top K 控制返回数量，不保证相关性。相似度不是答案正确率，也不存在跨模型通用的可靠阈值。

## 自定义 Loader

### 接口与职责

Loader 将不同来源的数据转换为统一的 `Document` 对象：

```text
数据源 → 获取内容 → 解析与清洗 → list[Document]
```

在 LlamaIndex 中，可继承 `BaseReader` 并实现 `load_data()`。接口约定负责与后续流程衔接，具体的数据读取、格式解析和异常处理仍需由实现提供。

Loader 负责恢复业务结构，Splitter 负责按模型输入预算切分。区分这两个职责，可以避免将文件解析、向量化和模型调用耦合在同一个组件中。

### PolicyReader 实现

[custom_loader.py](custom_loader.py) 中的 `PolicyReader` 支持带 Markdown 风格标题的 `.txt`、`.md` 文件：

1. 以 UTF-8 或带 BOM 的 UTF-8 严格解码，避免静默丢失无法解码的内容。
2. 逐行识别一级至六级标题，并维护标题层级。
3. 将章节正文与标题路径组合为 Document 正文，保留片段所需的语义背景。
4. 在 metadata 中记录相对来源路径、章节和正文行范围。
5. 根据来源、章节及同名章节序号生成文档 ID，保持重复加载时的身份一致性。

在模块目录中可直接调用：

```python
from pathlib import Path
from custom_loader import PolicyReader

reader = PolicyReader()
documents = reader.load_data(
    Path("../../data/公司员工休假福利管理制度.txt"),
    extra_info={"source": "公司员工休假福利管理制度.txt"},
)

for document in documents:
    print(document.text)
    print(document.metadata)
```

也可以通过 `file_extractor` 将自定义 Reader 注册给目录加载器：

```python
from pathlib import Path
from llama_index.core import SimpleDirectoryReader
from custom_loader import PolicyReader

root = Path("data").resolve()
documents = SimpleDirectoryReader(
    input_dir=str(root),
    required_exts=[".txt", ".md"],
    file_extractor={".txt": PolicyReader(), ".md": PolicyReader()},
    file_metadata=lambda path: {"source": Path(path).resolve().relative_to(root).as_posix()},
    raise_on_error=True,
).load_data()
```

当前主流程采用逐文件调用方式，保留相对来源路径并直接报告读取错误。

### 身份、追溯与解析边界

稳定文档 ID 有助于关联和更新，但不会自动实现去重或增量索引。增量处理还需要内容哈希、版本比较、旧节点删除和重新索引等逻辑。使用数据库主键或业务记录 ID 通常比基于标题构造身份更稳定。

`PolicyReader` 的文档 ID 不包含正文，因此同一章节的正文更新通常不会改变 ID；文件或章节改名、移动，以及同名章节重排可能改变身份。节点继承的行号表示原章节范围，不是每个切片的精确行范围。

该解析器面向简单的 Markdown 风格制度文本，不支持完整 Markdown 语法、代码围栏或复杂表格。处理其他格式时，应选择能保留其业务语义的解析方式。

### 扩展到其他数据源

| 数据源 | 获取与解析方式 | Document 单元及元数据 |
| --- | --- | --- |
| 私有 HTTP 接口 | 认证请求、分页、超时与重试，解析响应字段 | 知识文章；文章 ID、标题、URL、更新时间 |
| 数据库 | 参数化查询，将所需字段组织为可读文本 | 业务记录；主键、表名、版本 |
| PDF | 文本与布局解析，扫描件使用 OCR，恢复阅读顺序和表格语义 | 页面或章节；页码、位置、标题 |
| 自定义二进制格式 | 按协议解码结构，再提取正文 | 业务单元；记录 ID、源文件、版本 |

不同数据源可以复用同一输出契约，后续切分与检索无需感知底层读取方式。涉及外部解析服务时，还需要明确内容传输、认证和失败重试的处理方式。

## 使用 PaddleOCR 加载图片与扫描 PDF

`PaddleOCRReader` 位于 [custom_loader.py](custom_loader.py)，将 PaddleOCR 3.x 的识别结果转换为 LlamaIndex Document。数据流为：

```text
图片 / PDF → PaddleOCR.predict() → 文本行及置信度 → 按页 Document → Splitter → 向量索引
```

### 安装与运行

在项目根目录安装可选依赖：

```bash
python -m pip install -r 01_rag_data_engineering/rag_demo/requirements-ocr.txt
```

默认使用 CPU 和 PP-OCRv5 mobile 检测、识别模型。依赖按需导入，模型在首次加载 OCR 文件时初始化，后续文件复用同一实例。首次初始化可能下载模型权重，OCR 推理在本地执行，不需要厂商 API Key。

```bash
# 识别并预览，不调用生成或向量 API
python 01_rag_data_engineering/rag_demo/rag_demo.py --reader ocr --inspect \
  --data-dir /path/to/scans --ocr-min-confidence 0.5

# 将识别内容用于 RAG；需要配置生成与向量模型
python 01_rag_data_engineering/rag_demo/rag_demo.py --reader ocr \
  --data-dir /path/to/scans --question "请假需要谁审批？"
```

OCR 模式可处理混合目录：图片和 PDF 使用 PaddleOCR，文本文件使用 PolicyReader。默认读取器仍为 `policy`，不会自动对新增图片执行识别。

### 直接调用

以下代码在模块目录执行：

```python
from pathlib import Path
from custom_loader import PaddleOCRReader

reader = PaddleOCRReader(min_confidence=0.5)
documents = reader.load_data(
    Path("data/scan.pdf"),
    extra_info={"source": "scan.pdf"},
)

for document in documents:
    print(document.metadata["page_number"])
    print(document.text)
```

`ocr_options` 可传入 PaddleOCR 初始化参数，例如启用页面方向检测：

```python
reader = PaddleOCRReader(
    ocr_options={"use_doc_orientation_classify": True},
)
```

默认关闭页面方向检测、图像矫正和文本行方向分类，适用于方向正确的扫描件。处理旋转或弯曲文档时可按需求启用对应模块，其额外模型也可能需要下载。也可通过 `engine=` 注入已有 PaddleOCR 实例；该参数不能与 `ocr_options` 同时使用。

### 文档与元数据

每个包含有效识别文本的页面生成一个 Document，正文按 OCR 返回的文本行顺序拼接。

| 字段 | 含义 |
| --- | --- |
| `source` | 来源标识，默认文件名，可通过 `extra_info` 设置相对路径 |
| `page_number` | 从 1 开始的页码；单张图片为第 1 页 |
| `reader` | 固定为 `paddleocr` |
| `ocr_line_count` | 过滤后保留的文本行数量 |
| `ocr_mean_confidence` | 保留文本行的平均识别置信度 |

`min_confidence` 的范围为 0～1，默认 0.5。空文本和低于阈值的文本行被过滤；空白页不生成 Document，也不改变后续页面的原始页码。较高阈值可能丢失有效内容，识别置信度也不等于事实可靠性或回答正确率。

页面元数据不参与向量化；检索输出保留来源及页码。文档 ID 由来源与页码确定，不依赖识别正文。页面插入或重排后，持久化系统需要同步更新旧节点。

### 适用范围

该 Reader 用于文本识别，不重建表格单元格、标题层级或多栏阅读顺序。复杂版面应使用结构化文档解析流程，而不是直接将 OCR 文本行拼接视为完整的文档结构。

PDF 始终通过 OCR 识别，不自动优先读取已有文本层。对于文本型 PDF，原生文本提取通常更直接。文件读取、推理或响应校验失败时抛出异常；所有页面均为空时返回空列表，目录加载层会在没有任何有效正文时报错。

## 结果分析与调优

先判断检索结果是否包含回答所需的证据，再分析生成模型是否正确使用了证据。

| 现象 | 检查方向 |
| --- | --- |
| 未检索到相关条款 | 原始内容是否成功加载、切片是否保留语义、Embedding 模型是否匹配 |
| 检索到局部规则，但遗漏流程或例外 | Document 边界、切片大小、Top K 是否覆盖完整上下文 |
| 检索结果包含大量无关内容 | 切片是否过大、Top K 是否过高、是否需要过滤或重排序 |
| 证据正确但回答不准确 | 提示词约束、上下文组织、生成模型表现及引用是否受证据支持 |
| 对资料之外的问题给出确定答案 | 是否具备资料不足判定、拒答逻辑及相应评估样本 |

可固定问题，分别调整 Reader、切分参数和 Top K，比较结果变化。例如“怎么休事假？需要提前多久申请？”可能同时需要休假条款和申请流程；“公司的报销额度是多少？”可用于观察资料不足时的行为。

RAG 通过提供外部上下文增强生成，不涉及模型参数训练，也不能消除幻觉。当前提示词要求引用来源、说明资料不足，但没有自动验证引用，也没有独立的检索相关性判定机制。

## 测试与实现范围

运行测试：

```bash
python -m unittest discover -s 01_rag_data_engineering -p 'test_*.py' -v
```

[test_rag.py](test_rag.py) 和 [test_ocr_loader.py](test_ocr_loader.py) 使用临时文件和模拟 API/OCR 响应，覆盖文档来源与 ID、末节保留、异常输入、节点关系、渠道配置以及检索证据向生成阶段的传递。测试不调用真实模型服务；实际鉴权、网络、模型权限和回答质量需单独验证。

当前实现范围：

- 使用内存向量索引，不包含持久化与增量更新。
- 支持单次问答，不维护多轮会话历史。
- 支持 sentence/token 切分，不包含语义切分、句子窗口检索或重排序。
- 展示来源片段，但不执行自动引用校验或完整的提示注入防护。
- 日志记录阶段计数；API 异常只输出类型与 HTTP 状态，不输出请求头、配置字典或原始响应体。

## 参考文档

- [LlamaIndex 目录加载器与 file_extractor](https://developers.llamaindex.ai/python/framework/module_guides/loading/simpledirectoryreader/)
- [LlamaIndex Reader 接口](https://developers.llamaindex.ai/python/framework-api-reference/readers/)
- [LlamaIndex OpenAILike](https://developers.llamaindex.ai/python/framework-api-reference/llms/openai_like/)
- [LlamaIndex OpenAILikeEmbedding](https://developers.llamaindex.ai/python/framework-api-reference/embeddings/openai_like/)
- [智谱 OpenAI 兼容接口](https://docs.bigmodel.cn/cn/guide/develop/openai/introduction) 与 [Embedding-3](https://docs.bigmodel.cn/cn/guide/models/embedding/embedding-3)
- [DeepSeek API](https://api-docs.deepseek.com/)
- [OpenAI GPT-4.1 mini](https://developers.openai.com/api/docs/models/gpt-4.1-mini) 与 [text-embedding-3-small](https://developers.openai.com/api/docs/models/text-embedding-3-small)
- [百炼 Base URL](https://help.aliyun.com/zh/model-studio/base-url) 与 [文本向量接口](https://help.aliyun.com/zh/model-studio/text-embedding-synchronous-api)

- [PaddleOCR 通用 OCR 接口](https://github.com/PaddlePaddle/PaddleOCR/blob/main/docs/version3.x/pipeline_usage/OCR.en.md)
