"""切分与版本化索引：完整快照发布，未变化文本的向量复用。

新版本写入独立目录后才替换 CURRENT 指针。解析、模型调用或写盘失败时，
查询仍能加载上一个完整版本。删除文件通过新快照排除其节点，不遗留旧命中。
"""

from collections import Counter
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
    """使用索引的 tokenizer 计算文本长度，作为切分和上下文预算的单位。"""
    return len(TOKENIZER.encode(text, disallowed_special=()))


def section_groups(documents, budget):
    """把相邻短正文一起检索，保留页界、表格边界和每节出处。"""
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
    """创建带稳定 ID 的检索节点，并为相邻短章节记录可追溯的上下文窗口。"""
    if not 128 <= chunk_size <= 2048 or not 0 <= overlap < chunk_size // 2:
        raise ValueError("chunk_size 需为 128～2048，overlap 需小于 chunk_size 的一半")
    nodes = []
    windows = {}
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
    """读取源目录并切片，同时返回原始 Document 和供索引使用的 Node。"""
    docs = DirectoryLoader().load_data(root)
    return docs, split_documents(docs, chunk_size, overlap)


def inspect_documents(data_dir, chunk_size, overlap):
    """返回文档解析、片段统计和原文，供 CLI 与 API 使用。"""
    docs, nodes = parse_nodes(data_dir, chunk_size, overlap)
    stats = {'files': len({d.metadata['source'] for d in nodes}), 'documents': len(docs),
             'nodes': len(nodes), 'by_format': dict(Counter(Path(d.metadata.get('source') or d.metadata['file_path']).suffix for d in docs)),
             'table_records': sum(d.metadata.get('kind') == 'table' for d in docs),
             'max_node_tokens': max(token_count(n.text) for n in nodes)}
    return {'summary': stats, 'documents': [d.to_dict() for d in docs], 'nodes': [n.to_dict() for n in nodes]}


def write_json(path, value):
    """先写好临时文件再原子替换目标，使读取方始终看到完整 JSON。"""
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
    """解析并校验 CURRENT 指针，返回当前快照目录。"""
    pointer = Path(index_dir) / "CURRENT"
    if not pointer.exists():
        raise ValueError("索引尚未建立，请先执行 build")
    revision = pointer.read_text().strip()
    if len(revision) != 32 or any(c not in '0123456789abcdef' for c in revision):
        raise ValueError("索引版本指针损坏")
    return Path(index_dir) / "revisions" / revision


def read_index_version(index_dir):
    """校验清单、节点摘要和向量维度，返回快照目录、清单及节点。"""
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
    """校验向量为非空、有限且同维的非零向量，并返回维度。"""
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
    """在构建期间独占索引目录，其他构建进程持锁时立即报告冲突。"""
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
    """构建或复用索引快照。配置兼容时复用未变化文本的向量，新快照写完后原子切换 CURRENT，返回变更和复用统计。"""
    data_dir, index_dir = Path(data_dir).resolve(), Path(index_dir).resolve()
    spec = {"parser_version": PARSER_VERSION, "chunk_size": chunk_size, "overlap": overlap,
            "tokenizer": "cl100k_base", "embedding": embedding_identity}
    # 即使复用旧索引，也先校验参数，避免无效参数被静默忽略。
    split_documents([], chunk_size, overlap)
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
        documents, nodes = parse_nodes(data_dir, chunk_size, overlap)
        cache = {digest(n.text): n.embedding for n in old_nodes} if old_meta.get('spec') == spec and not rebuild else {}
        missing = list(dict.fromkeys(n.text for n in nodes if digest(n.text) not in cache))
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
