"""通过 MCP Streamable HTTP 提供资料搜索和原文读取。"""

import argparse
import json
import os
import re
from pathlib import Path

from mcp.server.fastmcp import FastMCP

from src.schemas import DEFAULT_CORPUS, Source


def search_terms(text: str) -> set[str]:
    """英文按词匹配，中文按相邻两字匹配，同时保留词组完整匹配权重。"""
    text = text.casefold()
    words = set(re.findall(r"[a-z0-9]+", text))
    for token in re.findall(r"[\u4e00-\u9fff]+", text):
        words.update(token[i : i + 2] for i in range(len(token) - 1))
    return words


def create_server(corpus: Path, host: str, port: int) -> FastMCP:
    """载入经过验证的资料，建立只读搜索与读取接口。"""
    rows = [Source.model_validate(row) for row in json.loads(corpus.read_text())]
    records = {row.id: row for row in rows}
    if not records or len(records) != len(rows):
        raise ValueError("资料库为空或来源 ID 重复")
    server = FastMCP(
        "WritingResearch", host=host, port=port, stateless_http=True, json_response=True
    )

    @server.tool()
    def search_sources(query: str, limit: int = 4) -> dict:
        """按主题检索资料目录，返回 ID、标题、出处。请用 read_source 获取可引用正文。"""
        if not query.strip() or not 1 <= limit <= 10:
            raise ValueError("查询不能为空，limit 取 1 至 10")
        query_terms = search_terms(query)
        scored = []
        for row in rows:
            exact = sum(tag.casefold() in query.casefold() for tag in row.tags)
            matched = query_terms & search_terms(row.title + " " + row.text)
            score = 6 * exact + len(matched)
            # 长查询里单个“参数”等通用词不足以构成检索命中。
            phrase_match = query.casefold() in (row.title + " " + row.text).casefold()
            if exact or phrase_match or len(matched) >= 3:
                scored.append((score, row))
        scored.sort(key=lambda entry: (-entry[0], entry[1].id))
        return {
            "results": [
                row.model_dump(include={"id", "title", "uri", "origin"})
                for _, row in scored[:limit]
            ]
        }

    @server.tool()
    def read_source(source_id: str) -> dict:
        """通过资料目录提供的 ID 读取完整来源、正文及来源类型。"""
        if source_id not in records:
            raise ValueError("未找到该来源 ID")
        return records[source_id].model_dump()

    return server


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8532)
    parser.add_argument(
        "--corpus", type=Path, default=os.getenv("WRITING_CORPUS", DEFAULT_CORPUS)
    )
    args = parser.parse_args()
    create_server(args.corpus, args.host, args.port).run(transport="streamable-http")
