"""研究工具客户端。通过 MCP 发现与调用工具，仅对临时传输错误重试。"""

import asyncio
import json
from builtins import BaseExceptionGroup
from urllib.parse import urlsplit

import httpx
from anyio import BrokenResourceError, ClosedResourceError, EndOfStream
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from mcp.shared.exceptions import McpError

from .schemas import Source


def _is_transient_error(exc: BaseException) -> bool:
    """识别 SDK 任务组中的传输错误，参数错误与未知来源无需重试。"""
    if isinstance(exc, BaseExceptionGroup):
        return bool(exc.exceptions) and all(
            _is_transient_error(item) for item in exc.exceptions
        )
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in (408, 429, 500, 502, 503, 504)
    if isinstance(exc, McpError):
        return exc.error.code == 408
    return isinstance(
        exc,
        (
            TimeoutError,
            ConnectionError,
            httpx.TransportError,
            EndOfStream,
            ClosedResourceError,
            BrokenResourceError,
        ),
    )


class ResearchMCPClient:
    """一次研究使用一个 MCP 会话，连接失效时重新发现工具。"""

    def __init__(self, url: str, attempts: int = 3, timeout: float = 12):
        """配置服务器端点与每次传输的超时、重试预算。"""
        self.url = url
        self.attempts = attempts
        self.timeout = timeout

    async def _search_and_read_sources(self, queries: list[str]) -> list[dict]:
        """发现两个必需工具，先请求目录再通过来源 ID 读取正文。"""
        local = urlsplit(self.url).hostname in {"127.0.0.1", "localhost", "::1"}
        async with (
            httpx.AsyncClient(trust_env=not local, timeout=self.timeout) as client,
            streamable_http_client(self.url, http_client=client) as (
                read_stream,
                write_stream,
                _,
            ),
            ClientSession(read_stream, write_stream) as session,
        ):
            await session.initialize()
            available = {tool.name for tool in (await session.list_tools()).tools}
            if not {"search_sources", "read_source"} <= available:
                raise ValueError("MCP 缺少 search_sources 或 read_source")

            async def call_tool(name: str, arguments: dict) -> dict:
                """兼容 MCP 结构化结果与文本形式的 JSON 结果。"""
                result = await session.call_tool(name, arguments=arguments)
                if result.isError:
                    raise ValueError(f"MCP 工具 {name} 未能执行")
                payload = getattr(result, "structuredContent", None)
                return (
                    payload
                    if payload is not None
                    else json.loads(result.content[0].text)
                )

            ids = []
            for query in queries:
                matches = await call_tool(
                    "search_sources", {"query": query, "limit": 4}
                )
                ids.extend(row["id"] for row in matches["results"])
            sources = []
            for key in list(dict.fromkeys(ids))[:6]:
                record = Source.model_validate(
                    await call_tool("read_source", {"source_id": key})
                )
                if record.id != key:
                    raise ValueError("MCP 原文与请求的来源 ID 不一致")
                sources.append(record.model_dump())
            return sources

    async def fetch_sources(self, queries: list[str]) -> tuple[list[dict], int]:
        """返回读取成功的原文与尝试次数，重试不会重启写作任务。"""
        for attempt in range(1, self.attempts + 1):
            try:
                async with asyncio.timeout(self.timeout):
                    return await self._search_and_read_sources(queries), attempt
            except Exception as exc:
                if attempt >= self.attempts or not _is_transient_error(exc):
                    raise
                await asyncio.sleep(0.1 * 2 ** (attempt - 1))
        raise RuntimeError("MCP 重试次数必须为正数")
