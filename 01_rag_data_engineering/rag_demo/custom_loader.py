"""
将制度文本或 OCR 识别结果转换为带来源信息的 Document
    - 支持 UTF-8 编码的 .txt/.md 文件及 ATX 标题层级
    - 解析范围不包含代码围栏、复杂表格和完整 Markdown 语法
"""

from collections import Counter
from collections.abc import Mapping
from hashlib import sha256
import math
from pathlib import Path
import re
from typing import Any

from llama_index.core import Document
from llama_index.core.readers.base import BaseReader


class PolicyReader(BaseReader):
    """
    按标题组织制度文本，把同一文件中可独立引用的章节读成多个 Document

    标题从行首的 1 到 6 个 '#' 和随后的空白识别
        - 相邻标题之间有有效正文时，该段正文形成一个 Document ，并保留完整标题路径
            - 例如，"第二章"下面的 "### 病假"和"### 事假"各有正文时会生成两份文档；加粗的条款名则留在正文中。
        - 后续切分器会在每份 Document 内相关规则（如 token 预算、重叠等）生成用于检索的 Node
    """

    def load_data(
        self, file: str | Path, extra_info: dict[str, Any] | None = None
    ) -> list[Document]:
        r"""
        读取一个制度文件，按原文顺序返回各章节的 Document

        Args:
            file: UTF-8 编码的本地 .txt 或 .md 文件，支持 BOM。
            extra_info: 复制到各章节的附加元数据。source 是来源标识，默认取文件名。
                解析生成的章节和行号字段优先于同名附加字段。

        Returns:
            每份 Document 的 text 由标题路径、空行和章节正文组成。metadata 中的
            section 保存标题路径，line_start 和 line_end 是首末有效正文行在文件中的
            行号（从 1 开始，含两端）。首个标题前的正文用文件名去掉扩展名作为
            section。跳过仅含空白或分隔线 --- 的段落，整份文件无有效正文时返回 []。
            文档 ID 由 source、标题路径及同名章节出现的序号生成。

        Raises:
            ValueError: 文件扩展名不受支持或内容无法按 UTF-8 解码。
            OSError: 文件不存在或读取失败。

        例如，下面的文件只有一个来源，“休假”标题下的两条规定各生成一份 Document：

        >>> from tempfile import TemporaryDirectory
        >>> text = "## 休假\n### 病假\n提交病假申请。\n### 事假\n填写事假原因。"
        >>> with TemporaryDirectory() as folder:
        ...     path = Path(folder) / "手册.txt"
        ...     _ = path.write_text(text, encoding="utf-8")
        ...     docs = PolicyReader().load_data(path)
        >>> [doc.metadata["section"] for doc in docs]
        ['休假 / 病假', '休假 / 事假']
        >>> doc = docs[1]
        >>> doc.text
        '休假 / 事假\n\n填写事假原因。'
        >>> doc.metadata["source"], doc.metadata["line_start"], doc.metadata["line_end"]
        ('手册.txt', 5, 5)
        """
        path = Path(file)
        if path.suffix.lower() not in {".txt", ".md"}:
            raise ValueError("PolicyReader 只支持 .txt 和 .md 文件")
        # 解码失败时终止加载，防止不完整正文进入索引。
        # utf-8-sig 兼容 UTF-8 文件及可选的 BOM。
        try:
            lines = path.read_text(encoding="utf-8-sig").splitlines()
        except UnicodeError as exc:
            raise ValueError(f"{path.name} 不是有效 UTF-8，请先转换编码") from exc

        metadata = dict(extra_info or {})  # 保留调用方元数据对象
        source = str(metadata.get("source", path.name))
        headings: list[tuple[int, str]] = []
        body: list[tuple[int, str]] = []
        occurrences: Counter[str] = Counter()
        documents: list[Document] = []

        def flush() -> None:
            # 空白或仅含分隔线的章节不生成文档。
            meaningful = [(n, s) for n, s in body if s.strip() and s.strip() != "---"]
            if not meaningful:
                body.clear()
                return
            section = " / ".join(title for _, title in headings) or path.stem
            occurrences[section] += 1
            identity = f"{source}:{section}:{occurrences[section]}"
            text = "\n".join(s for _, s in body).strip()
            # 身份由来源、标题路径及同名章节序号确定，不随正文修改而变化。
            # 改名、移动或同名章节重排可能改变 ID；跨版本更新应优先使用业务主键。
            documents.append(
                Document(
                    id_=sha256(identity.encode("utf-8")).hexdigest(),
                    text=f"{section}\n\n{text}",
                    metadata={
                        **metadata,
                        "source": source,
                        "section": section,
                        "line_start": meaningful[0][0],
                        "line_end": meaningful[-1][0],
                    },
                    # 定位字段仅用于追溯，不参与向量化或默认 LLM 元数据序列化。
                    # 标题路径已包含在正文中，排除 section 可防止重复输入。
                    excluded_embed_metadata_keys=[
                        "source", "section", "line_start", "line_end"
                    ],
                    excluded_llm_metadata_keys=[
                        "source", "section", "line_start", "line_end"
                    ],
                )
            )
            body.clear()

        for number, line in enumerate(lines, start=1):
            match = re.match(r"^(#{1,6})\s+(.+?)\s*$", line)
            if match:
                flush()
                level, title = len(match[1]), match[2]
                # 保留当前标题的祖先层级，移除同级和下级标题。
                headings[:] = [(depth, name) for depth, name in headings if depth < level]
                headings.append((level, title))
            else:
                body.append((number, line))
        flush()  # 输出尚未处理的末尾章节。
        return documents


class PaddleOCRReader(BaseReader):
    """通过 PaddleOCR 3.x 识别图片和 PDF，每个非空页面返回一个 Document。

    模型在首次读取时初始化并复用。正文按 OCR 返回顺序拼接，不重建表格、
    标题层级或多栏阅读顺序。页面元数据不参与向量化和默认 LLM 序列化。
    """

    SUPPORTED_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".pdf"}

    def __init__(
        self,
        *,
        min_confidence: float = 0.5,
        ocr_options: dict[str, Any] | None = None,
        engine: Any = None,
    ) -> None:
        """设置文本行过滤阈值和 PaddleOCR 初始化选项。

        engine 可注入已有的 PaddleOCR 实例或实现 predict(input=...) 的适配器。
        ocr_options 传给 PaddleOCR 构造函数，不能与 engine 同时指定。
        """
        super().__init__()
        if not math.isfinite(min_confidence) or not 0 <= min_confidence <= 1:
            raise ValueError("min_confidence 必须在 0～1 之间")
        if engine is not None and ocr_options is not None:
            raise ValueError("engine 与 ocr_options 不能同时指定")
        self.min_confidence = min_confidence
        self._engine = engine
        self._ocr_options = {
            "device": "cpu",
            "text_detection_model_name": "PP-OCRv5_mobile_det",
            "text_recognition_model_name": "PP-OCRv5_mobile_rec",
            "use_doc_orientation_classify": False,
            "use_doc_unwarping": False,
            "use_textline_orientation": False,
            **(ocr_options or {}),
        }

    def _get_engine(self):
        if self._engine is None:
            # 普通文本路径不导入 Paddle，也不触发模型初始化或权重下载。
            try:
                from paddleocr import PaddleOCR
            except ImportError as exc:
                raise RuntimeError(
                    "OCR 依赖缺失，请安装 01_rag_data_engineering/requirements-ocr.txt"
                ) from exc
            self._engine = PaddleOCR(**self._ocr_options)
        return self._engine

    def load_data(
        self, file: str | Path, extra_info: dict[str, Any] | None = None
    ) -> list[Document]:
        """识别本地文件，过滤低置信度文本并按页返回文档。

        source 默认取文件名，可由 extra_info 提供相对路径或业务来源标识。
        page_number 从 1 开始，空白页或全部文本被过滤的页面不生成文档。
        文件不可读、推理失败或响应结构不匹配时抛出异常，不返回部分结果。
        """
        path = Path(file)
        if path.suffix.lower() not in self.SUPPORTED_SUFFIXES:
            raise ValueError("PaddleOCRReader 支持 PNG、JPEG、BMP 和 PDF")
        if not path.is_file():
            raise FileNotFoundError(f"OCR 文件不存在：{path.name}")
        info = dict(extra_info or {})
        source = str(info.get("source", path.name))
        documents = []
        for result in self._get_engine().predict(input=str(path)):
            # PaddleOCR Result.json 提供可序列化字典；不保留其中的绝对输入路径。
            payload = result.json if hasattr(result, "json") else result
            if not isinstance(payload, Mapping):
                raise ValueError("OCR 结果必须为 PaddleOCR 3.x JSON 字典")
            page = payload.get("res", payload)
            if not isinstance(page, Mapping) or not {"rec_texts", "rec_scores"} <= page.keys():
                raise ValueError("OCR 结果缺少 rec_texts 或 rec_scores")
            texts, scores = page["rec_texts"], page["rec_scores"]
            if len(texts) != len(scores):
                raise ValueError("OCR 文本与置信度数量不一致")
            index = page.get("page_index")
            if index is None:
                if path.suffix.lower() == ".pdf":
                    raise ValueError("PDF OCR 结果缺少 page_index")
                number = 1
            elif isinstance(index, int) and not isinstance(index, bool) and index >= 0:
                number = index + 1
            else:
                raise ValueError("OCR page_index 必须为非负整数")
            kept_texts, kept_scores = [], []
            for text, score in zip(texts, scores, strict=True):
                if not isinstance(text, str):
                    raise ValueError("OCR 识别文本必须为字符串")
                score = float(score)
                if not math.isfinite(score) or not 0 <= score <= 1:
                    raise ValueError("OCR 置信度必须为 0～1 之间的有限值")
                if text.strip() and score >= self.min_confidence:
                    kept_texts.append(text.strip())
                    kept_scores.append(score)
            if not kept_texts:
                continue
            metadata = {
                **info,
                "source": source,
                "page_number": number,
                "reader": "paddleocr",
                "ocr_line_count": len(kept_texts),
                "ocr_mean_confidence": sum(kept_scores) / len(kept_scores),
            }
            # 页身份独立于识别文本；页面插入或重排后需重新处理旧索引。
            documents.append(Document(
                id_=sha256(f"paddleocr:{source}:page:{number}".encode()).hexdigest(),
                text="\n".join(kept_texts),
                metadata=metadata,
                excluded_embed_metadata_keys=list(metadata),
                excluded_llm_metadata_keys=list(metadata),
            ))
        return documents
