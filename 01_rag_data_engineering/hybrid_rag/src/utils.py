"""Hybrid RAG 共用的文件读写、文本处理、摘要计算和向量校验工具"""

import hashlib
import json
import logging
import os
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

import jieba
import numpy as np
import tiktoken

jieba.setLogLevel(logging.ERROR)
STOPWORDS = {"的", "了", "吗", "呢", "我", "你", "它", "请", "一下", "一个", "怎么", "如何", "可以", "是否"}


def encode_tokens(text):
    """
    按建库使用的编码规则将文本转换为 token 序列

    Params:
        text: 本次处理的输入文本

    Returns:
        cl100k_base 编码得到的整数序列
    """
    return tiktoken.get_encoding("cl100k_base").encode(text, disallowed_special=())


def digest(value) -> str:
    """
    对可序列化值计算稳定摘要，用于比较配置和标识内容

    Params:
        value: 可序列化为 JSON 的值

    Returns:
        对排序后的 JSON 表示计算的 SHA-256 十六进制字符串
    """
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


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


def source_files(root, *, supported_suffixes, allow_empty=False):
    """
    枚举可读取的源文件，跳过隐藏目录、锁文件和符号链接，并按路径排序

    Params:
        root: 要检查的根目录
        supported_suffixes: 允许纳入语料的文件扩展名集合或映射
        allow_empty: 是否允许返回空语料结果

    Returns:
        排序后的源文件 Path 列表
    """
    root = Path(root).resolve()
    if not root.is_dir():
        raise ValueError("数据目录不存在")
    files = sorted(p for p in root.rglob("*") if p.is_file() and not p.is_symlink()
                   and not p.name.startswith("~$") and p.suffix.lower() in supported_suffixes
                   and not any(x.startswith(".") for x in p.relative_to(root).parts))
    if not files and not allow_empty:
        raise ValueError("数据目录没有受支持的源文件")
    return files


def fingerprints(root, *, supported_suffixes, allow_empty=False):
    """
    计算各源文件内容的 SHA-256，以相对路径为键检测增删改

    Params:
        root: 要检查的根目录
        supported_suffixes: 允许纳入语料的文件扩展名集合或映射
        allow_empty: 是否允许返回空语料结果

    Returns:
        相对文件路径到原始文件字节 SHA-256 的映射
    """
    root = Path(root).resolve()
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in source_files(root, supported_suffixes=supported_suffixes, allow_empty=allow_empty)}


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


def canonical(text):
    """
    规范化大小写和标点，供原文证据和答案要点进行短语匹配

    Params:
        text: 本次处理的输入文本

    Returns:
        用于短语匹配的小写字符串，移除空白、标点和下划线
    """
    return re.sub(r"[\W_]+", "", text.lower())


def token_count(text):
    """
    按本项目的 cl100k_base 编码计算 token 数，即分词器把文本编码后得到的单元数

    Params:
        text: 本次处理的输入文本

    Returns:
        编码后的 token 数
    """
    return len(encode_tokens(text))


def write_json(path, value):
    """
    将 value 写成 UTF-8 JSON，避免读取方看到只写了一半的文件

    Params:
        path: 要写入的目标 JSON 文件
        value: 可序列化为 JSON 的值

    Description:
        在目标目录写完临时文件后替换目标，失败时清理临时文件
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as output:
        temporary = Path(output.name)
        try:
            json.dump(value, output, ensure_ascii=False, indent=2, allow_nan=False)
            output.write("\n")
            output.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def validate_vectors(vectors, expected=None):
    """
    检查一批向量并返回每条向量的数值个数，即向量维度

    每条向量都应等长、至少含一个非零值，且所有值都是有限数值
    传入 expected 时还要求维度与该值相同，避免新向量和已有索引使用不同长度

    Params:
        vectors: 一批待验证的数值向量
        expected: 已有索引要求的维度，可省略

    Returns:
        每条向量的维度，非法向量或维度冲突会抛出 ValueError
    """
    array = np.asarray(vectors, dtype=float)
    if array.ndim != 2 or not len(array) or not array.shape[1] or not np.isfinite(array).all():
        raise ValueError("Embedding 返回了空向量、非有限数值或不一致维度")
    if expected is not None and array.shape[1] != expected:
        raise ValueError("Embedding 维度与现有索引不一致，请重建")
    if (np.linalg.norm(array, axis=1) == 0).any():
        raise ValueError("Embedding 返回零向量")
    return array.shape[1]


def tokenize(text):
    """
    将中文文本切为 BM25 搜索词，排除停用词和纯标点

    Params:
        text: 本次处理的输入文本

    Returns:
        过滤停用词和标点后的中文搜索词列表
    """
    return [t for t in jieba.cut_for_search(text.lower())
            if re.search(r"[\w\u4e00-\u9fff]", t) and t not in STOPWORDS]
