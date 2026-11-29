"""
将源文件解析为可检索的文本片段，并把片段及其向量保存为索引

    - Document 是读取器从文件中提取的一段正文或一条表格记录
    - Node 是参与检索的片段
    - parse_nodes() 负责从文件生成节点
    - inspect_documents() 可用于查看结果
    - build_index() 负责计算向量并保存索引

    - 每次发布的完整索引称为一个快照
        - 保存在独立版本目录中
        - CURRENT 文件记录当前可用的版本号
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

from llama_index.core import VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import NodeRelationship, RelatedNodeInfo, TextNode

from .config import INDEX_DIR
from .loaders import PARSER_VERSION, fingerprints, DirectoryLoader
from .utils import digest, encode_tokens, token_count, validate_vectors, write_json

SCHEMA_VERSION = 1


class Pipeline:
    """管理一份语料目录及其索引，提供解析、预览、建库和读取当前版本的入口"""

    def __init__(self, data_dir, index_dir=INDEX_DIR):
        """
        绑定当前 Pipeline 使用的语料目录和索引目录

        Params:
            data_dir: 存放源文件的目录，后续解析时从这里读取
            index_dir: 存放索引版本的目录，默认使用项目配置中的 INDEX_DIR

        Description:
            - 将两个路径转为绝对路径并保存在实例上，读取语料和构建索引由后续方法触发
        """
        self.data_dir = Path(data_dir).resolve()
        self.index_dir = Path(index_dir).resolve()

    @staticmethod
    def _section_groups(documents, budget):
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

    @staticmethod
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
        # Step 1  用四分之三的预算挑选相邻短正文，加上标题和适用条件后再校验完整窗口
        for group in Pipeline._section_groups(documents, chunk_size * 3 // 4):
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
        # Step 2  逐条生成检索节点并关联来源 Document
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
                                        tokenizer=encode_tokens,
                                        secondary_chunking_regex=r"[^。！？；\n]+[。！？；\n]?")
            # 正文切分后再为每个片段加上相同的标题前缀，一条表格记录能放入剩余预算时会完整保留
            for part, text in enumerate(splitter.split_text(body)):
                content = prefix + text
                meta = {**m, "part": part + 1, "unit_id": doc.id_}
                node = TextNode(text=content, metadata=meta, id_=digest([doc.id_, part, content]),
                                relationships={NodeRelationship.SOURCE: RelatedNodeInfo(node_id=doc.id_)})
                node.excluded_embed_metadata_keys = list(meta)
                node.excluded_llm_metadata_keys = list(meta)
                nodes.append(node)
        return nodes

    def parse_nodes(self, chunk_size=512, overlap=64):
        """
        读取语料并同时返回切分前的文档和切分后的节点

        Params:
            chunk_size: 每个节点的 token 预算，包括附加到正文前的标题、章节和适用条件
            overlap: 同一份 Document 内相邻片段可重复的 token 数上限

        Description:
            - DirectoryLoader 按文件类型提取文档，再由 split_documents 逐份生成节点
            - inspect 和 build 均从这里取得解析结果，两种命令可以分别运行

        Returns:
            (docs, nodes) 元组，docs 保留章节或表格记录，nodes 保存供检索的文本片段
        """
        docs = DirectoryLoader().load_data(self.data_dir)
        return docs, self.split_documents(docs, chunk_size, overlap)

    def inspect_documents(self, chunk_size=512, overlap=64):
        """
        预览当前切分参数下的文档、节点及来源信息

        Params:
            chunk_size: 预览时每个节点的 token 预算
            overlap: 相邻正文片段可重复的 token 数上限

        Description:
            - 调用 parse_nodes 重新读取并切分本地文件，预览无需调用向量模型
            - 例如一份文件产生两条表格记录时，来源文件计一次，表格记录计两次

        Returns:
            包含 summary、documents 和 nodes 的字典，后两项分别是文档和节点的字典列表
            summary 给出文件数、文档数、节点数、各扩展名的文档数、表格记录数和最长节点的 token 数
        """
        docs, nodes = self.parse_nodes(chunk_size, overlap)
        stats = {'files': len({d.metadata['source'] for d in nodes}), 'documents': len(docs),
                 'nodes': len(nodes), 'by_format': dict(Counter(Path(d.metadata.get('source') or d.metadata['file_path']).suffix for d in docs)),
                 'table_records': sum(d.metadata.get('kind') == 'table' for d in docs),
                 'max_node_tokens': max(token_count(n.text) for n in nodes)}
        return {'summary': stats, 'documents': [d.to_dict() for d in docs], 'nodes': [n.to_dict() for n in nodes]}

    def current_revision(self):
        """
        定位当前已发布的索引版本目录

        Description:
            - 从实例的索引目录读取 CURRENT 文件，其中保存一个 32 位小写十六进制版本号
            - CURRENT 缺失或版本号格式错误时抛出 ValueError，版本内容由 read_index_version 校验

        Returns:
            当前版本的 Path 对象，路径形式为 index_dir/revisions/版本号
        """
        pointer = self.index_dir / "CURRENT"
        if not pointer.exists():
            raise ValueError("索引尚未建立，请先执行 build")
        revision = pointer.read_text().strip()
        if len(revision) != 32 or any(c not in '0123456789abcdef' for c in revision):
            raise ValueError("索引版本指针损坏")
        return self.index_dir / "revisions" / revision

    def read_index_version(self):
        """
        读取当前索引版本并校验保存的节点，供查询或后续建库复用

        Description:
            - 按 CURRENT 定位版本，读取 manifest.json 构建清单和 nodes.json 节点记录
            - 核对索引格式版本和节点记录的内容摘要，再检查节点数量、ID 唯一性及向量有效性

        Returns:
            (revision, meta, nodes) 元组，依次为版本目录路径、构建清单字典和带向量的 TextNode 列表
        """
        revision = self.current_revision()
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

    @contextmanager
    def _build_lock(self):
        """
        在构建期间为当前索引目录加锁

        Description:
            - 使用 with self._build_lock() 包住建库操作，同一目录已有任务持锁时立即抛出 ValueError
            - 退出 with 块时释放文件锁，即使块内发生异常也会释放

        Yields:
            获得锁后将控制权交给 with 块，锁的有效期覆盖整个块
        """
        self.index_dir.mkdir(parents=True, exist_ok=True)
        with (self.index_dir / '.build.lock').open('a') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise ValueError("另一个建库任务正在运行") from exc
            try:
                yield
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    def build_index(self, embed_model, embedding_identity, chunk_size=512, overlap=64,
                    rebuild=False):
        """
        根据源文件和建库配置构建或复用索引，返回本次构建统计

        Params:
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
        data_dir, index_dir = self.data_dir, self.index_dir
        spec = {"parser_version": PARSER_VERSION, "chunk_size": chunk_size, "overlap": overlap,
                "tokenizer": "cl100k_base", "embedding": embedding_identity}
        # 用空列表触发切分参数检查，目的是确保直接复用索引时也会报告无效参数
        self.split_documents([], chunk_size, overlap)

        # Step 1  获取写锁并比较文件指纹和配置，从读旧版本到发布新版本都由同一任务持锁
        with self._build_lock():

            # 文件级比较使用“相对路径 → 文件内容哈希”，改名、删除和内容变化都会反映在这张表中
            files = fingerprints(data_dir)
            # 首次运行时 CURRENT 尚未创建，保留这两个空值，直接从当前语料建库
            old_meta, old_nodes = {}, []
            # 如果 CURRENT 存在，尝试读取旧版本的清单和节点，若失败且未显式要求重建，则抛出异常
            if (index_dir / 'CURRENT').exists():
                try:
                    _, old_meta, old_nodes = self.read_index_version()
                except (ValueError, OSError, KeyError):
                    if not rebuild:
                        raise
                    # 旧版本无法读取时，显式重建仍可从源文件重新开始
                    old_meta, old_nodes = {}, []
                # 即使文件内容相同，切分配置或向量模型变化也可能改变节点或向量的含义
                if old_meta.get('spec') != spec and not rebuild:
                    raise ValueError("解析、切分或 Embedding 配置发生变化，请显式使用 --rebuild")
                # 配置和全部文件指纹均相同，可以整版复用，直接返回可省去解析、切分和模型调用
                if old_meta.get('spec') == spec and old_meta['files'] == files and not rebuild:
                    return {"status": "unchanged", "node_count": len(old_nodes), "embedded": 0,
                            "reused": len(old_nodes), "revision": old_meta['revision']}
            old_files = old_meta.get('files', {})
            changes = {"added": sorted(set(files) - set(old_files)),
                       "modified": sorted(k for k in files if k in old_files and files[k] != old_files[k]),
                       "deleted": sorted(set(old_files) - set(files))}
            # Step 2  重新解析当前全部文件，已删除文件的节点自然从新版本中移除
            documents, nodes = self.parse_nodes(chunk_size, overlap)
            # 用节点文本的哈希值查找旧向量，即使节点来自不同文件，相同文本也可共用一次计算结果
            cache = {digest(n.text): n.embedding for n in old_nodes} if old_meta.get('spec') == spec and not rebuild else {}
            # 例如首次遇到完整节点文本 A、B、A，只需计算 A 和 B；若上一版已缓存 A，本次只计算 B
            missing = list(dict.fromkeys(n.text for n in nodes if digest(n.text) not in cache))
            # Step 3  批量计算缺少的向量，并回填到本次所有节点
            if missing:
                vectors = embed_model.get_text_embedding_batch(missing, show_progress=False)
                if len(vectors) != len(missing):
                    raise ValueError("Embedding 响应数量与输入数量不一致")
                # 混用新旧向量前先校验维度，确保每个节点的向量可以在同一个索引中比较
                expected = old_meta.get('dimensions') if cache else None
                validate_vectors(vectors, expected)
                cache.update({digest(text): vector for text, vector in zip(missing, vectors)})
            # 按当前节点回填向量，文本相同的节点可以共享计算结果，同时保留各自的来源和定位信息
            for node in nodes:
                node.embedding = cache[digest(node.text)]
            dimensions = validate_vectors([n.embedding for n in nodes])
            # 再次比较文件内容的哈希值，如果建库期间语料发生变化，就停止发布这一版
            if fingerprints(data_dir) != files:
                raise ValueError("建库过程中源文件发生变化，请重试")
            # Step 4  写入独立版本目录，完成后切换 CURRENT
            revision_id = uuid.uuid4().hex
            revision = index_dir / 'revisions' / revision_id
            revision.mkdir(parents=True)

            # 尝试写入索引、节点和清单，若失败则删除新版本目录并抛出异常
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
                # 同一文件系统内替换指针是原子操作，首次发布创建 CURRENT，后续发布则一次切换到新版本
                os.replace(pointer, index_dir / 'CURRENT')
            except Exception:
                shutil.rmtree(revision)
                raise
            return stats
