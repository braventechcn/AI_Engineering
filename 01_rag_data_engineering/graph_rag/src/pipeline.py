"""切分与版本化索引：完整快照发布，未变化文本的向量复用。

新版本写入独立目录后才替换 CURRENT 指针。解析、模型调用或写盘失败时，
查询仍能加载上一个完整版本。删除文件通过新快照排除其节点，不遗留旧命中。
"""

import fcntl
import json
import os
import shutil
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import tiktoken
from llama_index.core import VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import NodeRelationship, RelatedNodeInfo, TextNode

from .config import digest
from .loaders import PARSER_VERSION, fingerprints, DirectoryLoader

TOKENIZER = tiktoken.get_encoding("cl100k_base")
SCHEMA_VERSION = 1


def token_count(text):
    """
    按本项目的 cl100k_base 编码计算 token 数，即分词器把文本编码后得到的单元数

    Params:
        text: 本次处理的输入文本

    Returns:
        编码后的 token 数
    """
    return len(TOKENIZER.encode(text, disallowed_special=()))


def section_groups(documents, budget):
    """
    按原文顺序把相邻正文分组，为命中后的上下文扩展准备材料

    Params:
        documents: 读取器按原文顺序返回的 Document
        budget: 多段正文合并时的 token 预算，估算时包含章节名、正文和分隔开销

    Description:
        - 来源、页码变化或加入下一段会超出预算时，先交出当前组
        - 表格记录独自成组，单段正文自身超过预算时也单独交给后续切分器

    Yields:
        每次产生一个 Document 列表，组内各段保留各自的来源和 ID
    """
    group, used = [], 0
    for doc in documents:
        m = doc.metadata
        cost = token_count(m['section'] + '\n' + doc.text) + 3
        if group:
            prev = group[-1].metadata
            if (m['source'] != prev['source'] or m.get('page_number') != prev.get('page_number')
                    or used + cost > budget or m['kind'] != 'text'):
                yield group
                group, used = [], 0
        if m['kind'] == 'text':
            group.append(doc)
            used += cost
        else:
            yield [doc]
    if group:
        yield group


def split_documents(documents, chunk_size=512, overlap=64):
    """
    将各份 Document 切成 TextNode，返回用于建库的节点列表

    Params:
        documents: Document 列表，按原文顺序排列
        chunk_size: 每块 token 预算，包含标题、章节和适用条件
        overlap: 相邻正文片段可重复的 token 数上限

    Description:
        - 每个节点保留来源 Document 的 ID，将标题和适用条件写进节点文本，使向量检索和关键词检索都能匹配这些信息
        - 若相邻短章节能放进同一块，就把合并后的文字记在 metadata["window"] 中，供检索命中后补充上下文
        - 例如 A、B 两节共享一个窗口时，建库仍分别保存 A、B 的节点，命中 A 后才展开两节正文

    Returns:
        TextNode 列表，按原文顺序排列
    """
    if not 128 <= chunk_size <= 2048 or not 0 <= overlap < chunk_size // 2:
        raise ValueError("chunk_size 需为 128～2048，overlap 需小于 chunk_size 的一半")
    nodes = []
    windows = {}
    # Step 1  在同一来源和页界内为相邻短正文建立可选窗口
    for group in section_groups(documents, chunk_size * 3 // 4):
        if len(group) > 1:
            first = group[0].metadata
            sections = '\n'.join(f"{d.metadata['section']}\n{d.text}" for d in group)
            text = f"文档：{first['title']}\n{first['applicability']}\n{sections}"
            if token_count(text) <= chunk_size:
                window = {'text': text, 'locator': '、'.join(dict.fromkeys(d.metadata['locator'] for d in group)),
                          'section': ' / '.join(dict.fromkeys(d.metadata['section'] for d in group)),
                          'unit_ids': [d.id_ for d in group]}
                for d in group:
                    windows[d.id_] = window
    # Step 2  给标题和章节预留 token，再为每个子片段建立来源关系
    for doc in documents:
        m = dict(doc.metadata)
        body = doc.text
        if doc.id_ in windows:
            m['window'] = windows[doc.id_]
        prefix = f"文档：{m['title']}\n章节：{m['section']}\n"
        if m['applicability']:
            prefix += m['applicability'] + "\n"
        available = chunk_size - token_count(prefix)
        if available <= overlap + 16:
            raise ValueError("标题和适用条件占用过多预算，请增大 chunk_size")
        splitter = SentenceSplitter(chunk_size=available, chunk_overlap=overlap,
                                    tokenizer=lambda t: TOKENIZER.encode(t, disallowed_special=()),
                                    secondary_chunking_regex=r"[^。！？；\n]+[。！？；\n]?")
        # 普通表格行作为一个 Document，只有超过预算的单行才继续切分。
        for part, text in enumerate(splitter.split_text(body)):
            content = prefix + text
            meta = {**m, "part": part + 1, "unit_id": doc.id_}
            node = TextNode(text=content, metadata=meta, id_=digest([doc.id_, part, content]),
                            relationships={NodeRelationship.SOURCE: RelatedNodeInfo(node_id=doc.id_)})
            node.excluded_embed_metadata_keys = list(meta)
            node.excluded_llm_metadata_keys = list(meta)
            nodes.append(node)
    return nodes


def parse_nodes(root, chunk_size, overlap):
    """
    按文件格式加载语料并生成可检索的文本片段

    Params:
        root: 语料目录
        chunk_size: 每个节点的 token 上限
        overlap: 相邻片段可重复的 token 上限

    Returns:
        (docs, nodes)，前者是章节或表格行，后者可直接交给向量索引
    """
    docs = DirectoryLoader().load_data(root)
    return docs, split_documents(docs, chunk_size, overlap)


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


def current_revision(index_dir):
    """
    定位当前已发布的索引版本目录

    Params:
        index_dir: 含 CURRENT 和 revisions 的索引目录

    Description:
        - 从指定的索引目录读取 CURRENT 文件，其中保存一个 32 位小写十六进制版本号
        - CURRENT 缺失或版本号格式错误时抛出 ValueError，版本内容由 read_index_version 校验

    Returns:
        当前版本的 Path 对象，路径形式为 index_dir/revisions/版本号
    """
    pointer = Path(index_dir) / "CURRENT"
    if not pointer.exists():
        raise ValueError("索引尚未建立，请先执行 build")
    revision = pointer.read_text().strip()
    if len(revision) != 32 or any(c not in '0123456789abcdef' for c in revision):
        raise ValueError("索引版本指针损坏")
    return Path(index_dir) / "revisions" / revision


def read_index_version(index_dir):
    """
    读取当前索引版本并校验保存的节点，供查询或后续建库复用

    Params:
        index_dir: 含 CURRENT 和 revisions 的索引目录

    Description:
        - 按 CURRENT 定位版本，读取 manifest.json 构建清单和 nodes.json 节点记录
        - 核对索引格式版本和节点记录的内容摘要，再检查节点数量、ID 唯一性及向量有效性

    Returns:
        (revision, meta, nodes) 元组，依次为版本目录路径、构建清单字典和带向量的 TextNode 列表
    """
    revision = current_revision(index_dir)
    meta = json.loads((revision / "manifest.json").read_text())
    if meta.get('schema_version') != SCHEMA_VERSION:
        raise ValueError("索引结构版本不兼容，请重建")
    records = json.loads((revision / "nodes.json").read_text())
    if digest(records) != meta['nodes_digest']:
        raise ValueError("索引节点校验失败，请重建")
    nodes = [TextNode.from_dict(n) for n in records]
    if len(nodes) != meta['node_count'] or len({n.node_id for n in nodes}) != len(nodes):
        raise ValueError("索引节点数量或标识异常")
    validate_vectors([n.embedding for n in nodes], meta['dimensions'])
    return revision, meta, nodes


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


@contextmanager
def build_lock(index_dir):
    """
    在构建期间为当前索引目录加锁

    Params:
        index_dir: 含 CURRENT 和 revisions 的索引目录

    Description:
        - 使用 with build_lock(index_dir) 包住建库操作，同一目录已有任务持锁时立即抛出 ValueError
        - 退出 with 块时释放文件锁，即使块内发生异常也会释放

    Yields:
        获得锁后将控制权交给 with 块，锁的有效期覆盖整个块
    """
    index_dir.mkdir(parents=True, exist_ok=True)
    with (index_dir / '.build.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("另一个建库任务正在运行") from exc
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def build_index(data_dir, index_dir, embed_model, embedding_identity, chunk_size=512, overlap=64,
                rebuild=False):
    """
    根据源文件和建库配置构建或复用索引，返回本次构建统计

    Params:
        data_dir: 源文件目录
        index_dir: 含 CURRENT 和 revisions 的索引目录
        embed_model: 提供 get_text_embedding_batch 方法的模型，用于批量计算节点向量
        embedding_identity: 标识向量模型的配置信息，写入构建清单，用于比较新旧配置
        chunk_size: 每个节点的 token 预算，包含标题、章节和适用条件
        overlap: 同一份 Document 内相邻片段可重复的 token 数上限
        rebuild: 为 True 时从源文件重新建库并重新计算向量

    Description:
        - 开头向 split_documents 传入空列表以校验参数，真正需要构建索引时才通过 parse_nodes 读取并切分文件
        - 默认情况下，配置和文件内容均未变化时直接复用当前版本，仅文件变化时重新解析并复用相同文本的旧向量
        - 已有索引的解析、切分或向量模型配置发生变化时，需要显式传入 rebuild=True
        - 新版本的向量索引、节点和清单均写入成功后才切换 CURRENT 版本，使后续查询读到完整版本

    Returns:
        统计字典 stats:
            - status 为 unchanged 或 built
            - revision 为版本号
            - node_count 为节点总数
            - embedded 统计本次送入模型的不同文本数
            - reused 统计复用旧向量的节点数
            - built 结果还包含文件数、文档数和新增、修改、删除的文件路径列表
    """
    data_dir, index_dir = Path(data_dir).resolve(), Path(index_dir).resolve()
    spec = {"parser_version": PARSER_VERSION, "chunk_size": chunk_size, "overlap": overlap,
            "tokenizer": "cl100k_base", "embedding": embedding_identity}
    # 即使复用旧索引，也先校验参数，避免无效参数被静默忽略。
    split_documents([], chunk_size, overlap)
    # Step 1  加写锁并比较配置与文件指纹，完全一致则整版复用
    with build_lock(index_dir):
        files = fingerprints(data_dir)
        old_meta, old_nodes = {}, []
        if (index_dir / 'CURRENT').exists():
            try:
                _, old_meta, old_nodes = read_index_version(index_dir)
            except (ValueError, OSError, KeyError):
                if not rebuild:
                    raise
                # 显式重建也用于恢复损坏快照，不依赖旧节点或旧向量。
                old_meta, old_nodes = {}, []
            if old_meta.get('spec') != spec and not rebuild:
                raise ValueError("解析、切分或 Embedding 配置发生变化，请显式使用 --rebuild")
            if old_meta.get('spec') == spec and old_meta['files'] == files and not rebuild:
                return {"status": "unchanged", "node_count": len(old_nodes), "embedded": 0,
                        "reused": len(old_nodes), "revision": old_meta['revision']}
        old_files = old_meta.get('files', {})
        changes = {"added": sorted(set(files) - set(old_files)),
                   "modified": sorted(k for k in files if k in old_files and files[k] != old_files[k]),
                   "deleted": sorted(set(old_files) - set(files))}
        # Step 2  解析当前全部文件，用完整节点文本的摘要查找可复用向量
        documents, nodes = parse_nodes(data_dir, chunk_size, overlap)
        cache = {digest(n.text): n.embedding for n in old_nodes} if old_meta.get('spec') == spec and not rebuild else {}
        missing = list(dict.fromkeys(n.text for n in nodes if digest(n.text) not in cache))
        # Step 3  只计算缺少的不同文本，校验维度后回填给所有节点
        if missing:
            vectors = embed_model.get_text_embedding_batch(missing, show_progress=False)
            if len(vectors) != len(missing):
                raise ValueError("Embedding 响应数量与输入数量不一致")
            expected = old_meta.get('dimensions') if cache else None
            validate_vectors(vectors, expected)
            cache.update({digest(text): vector for text, vector in zip(missing, vectors)})
        for node in nodes:
            node.embedding = cache[digest(node.text)]
        dimensions = validate_vectors([n.embedding for n in nodes])
        # 防止建库过程中源文件变化，导致指纹与已解析内容不对应。
        if fingerprints(data_dir) != files:
            raise ValueError("建库过程中源文件发生变化，请重试")
        # Step 4  先写入新版本的索引、节点和清单，最后原子切换 CURRENT
        revision_id = uuid.uuid4().hex
        revision = index_dir / 'revisions' / revision_id
        revision.mkdir(parents=True)
        try:
            index = VectorStoreIndex(nodes, embed_model=embed_model, show_progress=False)
            index.storage_context.persist(persist_dir=str(revision / 'storage'))
            records = [n.to_dict() for n in nodes]
            write_json(revision / 'nodes.json', records)
            stats = {"status": "built", "file_count": len(files), "document_count": len(documents),
                     "node_count": len(nodes), "embedded": len(missing),
                     "reused": sum(digest(n.text) in {digest(o.text) for o in old_nodes} for n in nodes)
                     if old_meta.get('spec') == spec and not rebuild else 0,
                     "revision": revision_id, **changes}
            manifest = {"schema_version": SCHEMA_VERSION, "revision": revision_id,
                        "created_at": datetime.now(timezone.utc).isoformat(), "spec": spec,
                        "dimensions": dimensions, "files": files, "nodes_digest": digest(records),
                        "node_count": len(nodes), "build": stats}
            write_json(revision / 'manifest.json', manifest)
            pointer = index_dir / f'.CURRENT-{revision_id}'
            pointer.write_text(revision_id + '\n')
            os.replace(pointer, index_dir / 'CURRENT')
        except Exception:
            shutil.rmtree(revision)
            raise
        return stats
