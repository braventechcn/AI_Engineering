"""验证异步任务的 REST 进度、并发保护及重试。"""

import asyncio
import time
from threading import Event

from fastapi.testclient import TestClient

from api import create_app
from src.mcp_client import ResearchMCPClient


def test_background_task_can_fail_and_resume(tmp_path, monkeypatch):
    """正在研究时仍可读取任务，暂时失败后可通过同一任务 ID 继续执行。"""
    started, proceed = Event(), Event()
    calls = []

    async def collect(self, queries):
        calls.append(queries)
        if len(calls) == 1:
            started.set()
            while not proceed.is_set():
                await asyncio.sleep(0.01)
            raise ConnectionError("research transport unavailable")
        return [
            dict(
                id="R01",
                title="工具",
                text="工具调用根据参数执行明确的操作。",
                origin="测试资料",
                uri="urn:example:R01",
                tags=["工具"],
            )
        ], 1

    def wait(client, path, status):
        end = time.monotonic() + 8
        while time.monotonic() < end:
            state = client.get(path).json()
            if state["status"] == status:
                return state
            time.sleep(0.015)
        raise AssertionError(state)

    monkeypatch.setattr(ResearchMCPClient, "fetch_sources", collect)
    with TestClient(create_app(storage=tmp_path)) as client:
        assert client.post("/v1/tasks", json={"topic": "  "}).status_code == 422
        assert client.get("/v1/tasks/missing").status_code == 404
        created = client.post("/v1/tasks", json={"topic": "工具调用"})
        assert created.status_code == 202
        path = "/v1/tasks/" + created.json()["id"]
        try:
            assert started.wait(4)
            assert client.get(path).status_code == 200
            assert client.post(path + "/resume").status_code == 409
        finally:
            proceed.set()
        wait(client, path, "failed")
        assert client.post(path + "/resume").status_code == 202
        task = wait(client, path, "completed")
        assert "urn:example:R01" in task["article"]
        assert client.post(path + "/resume").status_code == 409
        assert client.get("/v1/tasks").json()["tasks"][0]["id"] == task["id"]
