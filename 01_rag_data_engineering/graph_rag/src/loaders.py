"""按文件格式读取文档与独立表格，生成带来源的 LlamaIndex Document。

表格按行转换为“列名：值”，使每条记录脱离原页面后仍保留字段含义。
PDF 页码为物理页序号；DOCX 使用章节和块序号，避免虚构排版页码。
"""

import csv
import hashlib
import re
from pathlib import Path
from zipfile import BadZipFile

import pdfplumber
from docx import Document as WordDocument
from docx.table import Table
from llama_index.core import Document
from llama_index.core.readers.base import BaseReader
from openpyxl import load_workbook
from openpyxl.utils.exceptions import InvalidFileException

from .config import digest

PARSER_VERSION = 3


def normalize(text):
    """
    清理排版空白，保留英文词间空格

    Params:
        text: 本次处理的输入文本

    Returns:
        清理不可见字符和汉字间排版空格后的文本
    """
    text = text.replace("\u00a0", " ").replace("\u200b", "")
    # PDF 排版会在汉字之间插入空格；保留英文单词之间的分隔。
    text = re.sub(r"(?<=[\u4e00-\u9fff]) +(?=[\u4e00-\u9fff])", "", text)
    return text.strip()


def source_files(root, *, allow_empty=False):
    """
    枚举可读取的源文件，跳过隐藏目录、锁文件和符号链接，并按路径排序

    Params:
        root: 要检查的根目录
        allow_empty: 是否允许返回空语料结果

    Returns:
        排序后的源文件 Path 列表
    """
    root = Path(root).resolve()
    if not root.is_dir():
        raise ValueError("数据目录不存在")
    files = sorted(p for p in root.rglob("*") if p.is_file() and not p.is_symlink()
                   and not p.name.startswith("~$") and p.suffix.lower() in FILE_LOADERS
                   and not any(x.startswith(".") for x in p.relative_to(root).parts))
    if not files and not allow_empty:
        raise ValueError("数据目录没有受支持的源文件")
    return files


def fingerprints(root, *, allow_empty=False):
    """
    计算各源文件内容的 SHA-256，以相对路径为键检测增删改

    Params:
        root: 要检查的根目录
        allow_empty: 是否允许返回空语料结果

    Returns:
        相对文件路径到原始文件字节 SHA-256 的映射
    """
    root = Path(root).resolve()
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in source_files(root, allow_empty=allow_empty)}


def table_records(rows):
    """
    将内嵌表格转换为带行号的字段记录，两列问答表保留首条问答

    Params:
        rows: 按原始顺序排列的单元格行

    Returns:
        (表内序号, 字段文本) 列表，两列无表头问答从第一条开始计数
    """
    if not rows:
        return []
    headers = [normalize(str(x or "").replace("\n", "")) for x in rows[0]]
    # 支持无表头的两列 FAQ。不能把第一条问答当列名重复到后续记录中。
    faq = len(headers) == 2 and bool(re.search(r"[？?]$", headers[0]))
    records, start = (rows, 1) if faq else (rows[1:], 2)
    if faq:
        headers = ["问题", "回答"]
    result = []
    for number, row in enumerate(records, start):
        fields = [f"{headers[i] or f'列{i + 1}'}：{normalize(str(value).replace(chr(10), ' '))}"
                  for i, value in enumerate(row) if i < len(headers) and value not in (None, "")]
        if fields:
            result.append((number, "；".join(fields)))
    return result


def _documents_from_blocks(path, blocks, extra_info):
    """
    将章节和表格行转为 Document，保留可复现的 ID、定位信息与调用方元数据

    Params:
        path: 本次操作的文件路径
        blocks: 按原文顺序排列的类型、章节、位置、正文和页码五元组
        extra_info: 附加到各条 Document 的来源等元数据

    Returns:
        按块顺序生成的 Document 列表，每项携带独立的定位信息
    """
    title = re.sub(r"^\d+_", "", path.stem)
    all_text = "\n".join(b[3] for b in blocks)
    url = re.search(r"https://consumer\.huawei\.com/[^\s）)]+", all_text)
    applicable = re.search(r"适用产品[：:].*", all_text)
    applicability = applicable.group() if applicable else ''
    if applicable:
        # PDF 的适用版本可能在下一行续写，不能只保留第一行的版本范围。
        tail = all_text[applicable.end():].splitlines()
        for line in tail:
            if not line.strip():
                continue
            if re.fullmatch(r"(?:HarmonyOS\s*)?[\d.,，\s]+", line.strip()):
                applicability += ' ' + line.strip()
            else:
                break
    documents = []
    for index, (kind, section, locator, text, page) in enumerate(blocks):
        # 来源信息用于引用，不把采集日期或 URL 当作业务知识向量化。
        text = "\n".join(x for x in text.splitlines()
                         if not x.startswith(("来源：", "采集日期：", "适用产品：")))
        text = normalize(text)
        if not text:
            continue
        meta = {**(extra_info or {}), "source": (extra_info or {}).get("source", path.name), "file_type": path.suffix.lower(),
                "title": title, "section": section, "locator": locator, "kind": kind,
                "source_url": url.group() if url else "",
                "applicability": applicability}
        if page is not None:
            meta["page_number"] = page
        doc = Document(text=text, metadata=meta,
                       id_=digest([meta['source'], locator, section, index]))
        doc.excluded_embed_metadata_keys = list(meta)
        doc.excluded_llm_metadata_keys = list(meta)
        documents.append(doc)
    if not documents:
        raise ValueError(f"文件未解析出有效正文：{path.name}")
    return documents


class MarkdownLoader(BaseReader):
    """
    将 Markdown 文件中的正文和表格记录读成可独立引用的 Document

    每份 Document 都保留最近的标题，正文用原文行号范围定位，表格记录用表格起始行和记录序号定位
    例如同一标题下依次出现一段说明、一张有两条数据的表和一段补充说明，会依次得到四份 Document
    """

    def load_data(self, file: Path, extra_info: dict | None = None) -> list[Document]:
        """
        顺序扫描一个 Markdown 文件，按原文顺序返回解析得到的 Document 列表

        Params:
            file: Markdown 文件路径，支持 UTF-8 及带 BOM 的 UTF-8
            extra_info: 附加到每份 Document 的元数据，例如 {"source": "手册/功能.md"}

        Description:
            遇到标题或表格时保存前一段正文，表格按行保留列名和值
            metadata["kind"] 区分 text 和 table，metadata["locator"] 标记原文位置，整份文件没有有效内容时抛出 ValueError

        Returns:
            按读取顺序排列的 Document 列表，可交给 split_documents 逐条切分
        """
        path = Path(file)
        lines = path.read_text(encoding="utf-8-sig").splitlines()
        section, buffer, start = "正文", [], 1
        blocks = []

        def flush():
            """将已累计的正文合成一个块，清空缓冲区以便继续收集后面的正文"""
            if buffer:
                blocks.append(("text", section, f"行 {start}-{i}", "\n".join(buffer), None))
                buffer.clear()

        i = 0
        while i < len(lines):
            line = lines[i]
            if re.match(r"^#{1,6}\s", line):
                flush()
                section = line.lstrip("# ").strip()
                start = i + 2
            elif line.strip().startswith("|"):
                flush()
                table_start, rows = i + 1, []
                while i < len(lines) and lines[i].strip().startswith("|"):
                    cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                    if not all(re.fullmatch(r":?-+:?", c) for c in cells):
                        rows.append(cells)
                    i += 1
                for row, content in table_records(rows):
                    blocks.append(("table", section, f"表格起始行 {table_start} / 记录 {row}", content, None))
                start = i + 1
                continue
            elif line.strip() and line.strip() != "---":
                buffer.append(line)
            i += 1
        flush()
        return _documents_from_blocks(path, blocks, extra_info)


class DOCXLoader(BaseReader):
    """
    按章节组织 Word 正文，为内嵌表格的每条记录保留列名与位置

    LlamaIndex 的 DocxReader 用 docx2txt 将段落和单元格展开为整篇文本。
    规格问答需要单独检索表格行，因此在读取 Word 表格对象时将列名与值配对，
    例如“文档格式：.txt；大小：小于等于3M”。用章节、表格块和行号定位引文，
    避免依赖随字体、纸张和排版变化的页码。
    """

    def load_data(self, file: Path, extra_info: dict | None = None) -> list[Document]:
        """
        按 Word 正文顺序读取段落和表格，以块序号定位

        Params:
            file: 本次要读取的源文件路径
            extra_info: 附加到各条 Document 的来源等元数据

        Returns:
            按读取顺序排列的 Document 列表，可交给 split_documents 逐条切分
        """
        path = Path(file)
        doc = WordDocument(path)
        section, buffer, start = "正文", [], 1
        blocks = []

        def flush(end):
            """
            将累计正文写入当前章节，并清空缓冲区以便继续读取

            Params:
                end: 本段在 Word 正文中的结束位置
            """
            if buffer:
                blocks.append(("text", section, f"块 {start}-{end}", "\n".join(buffer), None))
                buffer.clear()

        for number, item in enumerate(doc.iter_inner_content(), 1):
            if isinstance(item, Table):
                flush(number - 1)
                for row, text in table_records([[c.text for c in r.cells] for r in item.rows]):
                    blocks.append(("table", section, f"表格块 {number} / 行 {row}", text, None))
                start = number + 1
            elif item.style.name == "Title" or item.style.name.startswith("Heading"):
                flush(number - 1)
                section, start = item.text, number + 1
            elif item.text.strip():
                buffer.append(item.text)
        flush(number if 'number' in locals() else 0)
        return _documents_from_blocks(path, blocks, extra_info)


class PDFLoader(BaseReader):
    """
    从文本型 PDF 提取可按页引用的正文和可按行引用的规格记录

    LlamaIndex 的 PDFReader 默认按页提取文本，表头和多行规格共享同一段页文本。
    为使一条规格离开该页后仍能区分大小、字数和页数，用表格几何边界恢复列名与值，
    并从正文提取区域排除已识别的表格，避免同一行以两种形式重复参与检索。
    本实现依赖文本层和可识别的表格边界；扫描件需要单独的 OCR 流程。
    """

    def load_data(self, file: Path, extra_info: dict | None = None) -> list[Document]:
        """
        读取 PDF 文本层和带边框表格，以物理页码定位

        Params:
            file: 本次要读取的源文件路径
            extra_info: 附加到各条 Document 的来源等元数据

        Returns:
            按读取顺序排列的 Document 列表，可交给 split_documents 逐条切分
        """
        path = Path(file)
        blocks = []
        section = "正文"
        with pdfplumber.open(path) as pdf:
            for number, page in enumerate(pdf.pages, 1):
                if not page.chars:
                    raise ValueError(f"{path.name} 第 {number} 页无文本层，请使用 OCR loader")
                tables = page.find_tables()
                # 从普通文本中排除表格区域，防止同一表格重复入库。
                def outside_tables(obj):
                    """判断 PDF 对象的中心是否位于所有表格之外，避免正文重复收录表格。"""
                    x = (obj.get("x0", 0) + obj.get("x1", 0)) / 2
                    y = (obj.get("top", 0) + obj.get("bottom", 0)) / 2
                    return not any(t.bbox[0] <= x <= t.bbox[2] and t.bbox[1] <= y <= t.bbox[3] for t in tables)

                lines = page.filter(outside_tables).extract_text_lines(return_chars=True)
                events = [(line['top'], "line", line) for line in lines]
                events += [(t.bbox[1], "table", t) for t in tables]
                buffer = []

                def flush():
                    """将累计正文写入当前章节，并清空缓冲区以便继续读取。"""
                    if buffer:
                        blocks.append(("text", section, f"第 {number} 页", "\n".join(buffer), number))
                        buffer.clear()

                for _, kind, event in sorted(events, key=lambda e: e[0]):
                    if kind == "table":
                        flush()
                        for row, text in table_records(event.extract()):
                            blocks.append(("table", section, f"第 {number} 页 / 表格行 {row}", text, number))
                    else:
                        text = normalize(event['text'])
                        sizes = [c['size'] for c in event['chars']]
                        if sizes and min(sizes) >= 12.5:
                            flush()
                            section = text
                        else:
                            buffer.append(text)
                flush()
        return _documents_from_blocks(path, blocks, extra_info)


def _sheet_records(rows, path, sheet, extra_info):
    """
    将首个非空行作为表头，将后续逻辑记录转为带工作表和行号的 Document

    Params:
        rows: 按原始顺序排列的单元格行
        path: 本次操作的文件路径
        sheet: 工作表或逻辑表名称
        extra_info: 附加到各条 Document 的来源等元数据

    Yields:
        每次产生一份 Document，正文为这一行的列名和值，metadata 记录来源与行号
    """
    source = (extra_info or {}).get("source", path.name)
    headers = None
    for number, cells in enumerate(rows, 1):
        values = ['' if v is None else str(v).strip() for v in cells]
        if not any(values):
            continue
        if headers is None:
            headers = values
            continue
        if any(values[len(headers):]):
            raise ValueError(f'{source} / {sheet} 记录 {number} 的字段超出表头')
        fields = []
        for col, value in enumerate(values[:len(headers)], 1):
            if value:
                label = headers[col - 1] or f'列{col}'
                if headers.count(label) > 1:
                    label = f'{label}（列{col}）'
                fields.append(f'{label}：{value}')
        loc = f'{sheet} / 行 {number}' if source.lower().endswith('.xlsx') else f'逻辑记录 {number}'
        meta = dict(source=source, title=source.rsplit('.', 1)[0], section=sheet,
                    file_type='.'+source.rsplit('.', 1)[1].lower(), kind='table', locator=loc,
                    applicability='', source_url='', row_number=number, sheet=sheet)
        meta = {**(extra_info or {}), **meta}
        doc = Document(text='；'.join(fields), metadata=meta, id_=digest([source,sheet,number]))
        doc.excluded_embed_metadata_keys = list(meta)
        doc.excluded_llm_metadata_keys = list(meta)
        yield doc


class CSVLoader(BaseReader):
    """读取 UTF-8 CSV，保留引号内的换行。"""

    def load_data(self, file: Path, extra_info: dict | None = None) -> list[Document]:
        """
        返回每条 CSV 逻辑记录，编码、字段数量或引号格式错误时报告源文件

        Params:
            file: 本次要读取的源文件路径
            extra_info: 附加到各条 Document 的来源等元数据

        Returns:
            按读取顺序排列的 Document 列表，可交给 split_documents 逐条切分
        """
        path = Path(file)
        try:
            with path.open(encoding="utf-8-sig", newline="") as stream:
                docs = list(_sheet_records(csv.reader(stream, strict=True), path, "CSV", extra_info))
        except (UnicodeError, csv.Error) as exc:
            raise ValueError(f"{path.name} 格式无效（CSV 使用 UTF-8）") from exc
        if not docs:
            raise ValueError(f"{path.name} 没有包含数据的记录")
        return docs


class XLSXLoader(BaseReader):
    """逐工作表读取 XLSX，保留公式表达式和单元格中的换行。"""

    def load_data(self, file: Path, extra_info: dict | None = None) -> list[Document]:
        """
        返回带工作表名称和实际行号的记录，空工作表自动跳过

        Params:
            file: 本次要读取的源文件路径
            extra_info: 附加到各条 Document 的来源等元数据

        Returns:
            按读取顺序排列的 Document 列表，可交给 split_documents 逐条切分
        """
        path = Path(file)
        try:
            book = load_workbook(path, read_only=True, data_only=False)
            try:
                docs = [doc for sheet in book.worksheets
                        for doc in _sheet_records(sheet.values, path, sheet.title, extra_info)]
            finally:
                book.close()
        except (BadZipFile, InvalidFileException) as exc:
            raise ValueError(f"{path.name} 不是有效的 XLSX 文件") from exc
        if not docs:
            raise ValueError(f"{path.name} 没有包含数据的记录")
        return docs


FILE_LOADERS = {
    ".md": MarkdownLoader(), ".docx": DOCXLoader(), ".pdf": PDFLoader(),
    ".csv": CSVLoader(), ".xlsx": XLSXLoader(),
}


class DirectoryLoader(BaseReader):
    """按扩展名选择文件加载器，并使用相对路径标识每个来源"""

    def load_data(self, directory: Path, extra_info: dict | None = None) -> list[Document]:
        """
        按路径顺序读取目录，将调用方元数据和相对来源路径传给各格式的读取器

        Params:
            directory: 输入目录
            extra_info: 附加到各条 Document 的来源等元数据

        Returns:
            按读取顺序排列的 Document 列表，可交给 split_documents 逐条切分
        """
        root = Path(directory).resolve()
        documents = []
        # Step 1  按稳定顺序枚举支持的文件，使用相对路径标识来源
        for path in source_files(root):
            loader = FILE_LOADERS[path.suffix.lower()]
            metadata = {**(extra_info or {}), "source": path.relative_to(root).as_posix()}
            # Step 2  展开每个文件的正文段与表格记录，按读取顺序交给切分器
            documents.extend(loader.load_data(path, extra_info=metadata))
        return documents
