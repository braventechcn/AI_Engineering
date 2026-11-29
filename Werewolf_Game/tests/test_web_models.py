"""真实 SDK 配合内存传输，验证每张现场牌桌使用自己的模型与可见输入。"""

import json

import httpx
from fastapi.testclient import TestClient
from openai import AsyncOpenAI

from api import create_app
from src import model_client
from src.game import GameStore


def test_web_model_configuration_and_resume(tmp_path, monkeypatch):
    """从第一夜开始检验模型固定、分桌凭据、失败恢复、身份可见性和客户端关闭。"""
    config_file = tmp_path / "test.env"
    monkeypatch.setattr(model_client, "ENV_FILE", config_file)
    for provider in ("GLM", "DEEPSEEK"):
        for name in ("API_KEY", "MODEL", "BASE_URL"):
            monkeypatch.delenv(f"{provider}_{name}", raising=False)
    providers = ("glm", "deepseek")
    secrets = {p: f"only-for-test-{p}" for p in providers}

    def set_models(suffix="original"):
        """模拟管理员在两盘开局后更改默认模型并重新启动服务。"""
        config_file.write_text(
            "\n".join(
                f"{p.upper()}_API_KEY={secrets[p]}\n{p.upper()}_MODEL={p}-{suffix}\n"
                f"{p.upper()}_BASE_URL=https://{p}.example.test/v1"
                for p in providers
            )
        )

    calls, clients = [], []

    def respond(request):
        """使用服务商地址与实际认证头核对路由，保留结构化模型消息供权限断言。"""
        provider = request.url.host.split(".")[0]
        assert request.headers["authorization"] == f"Bearer {secrets[provider]}"
        assert all(
            secret not in request.content.decode() for secret in secrets.values()
        )
        payload = json.loads(request.content)
        assert payload["model"] == provider + "-original"
        view = json.loads(payload["messages"][1]["content"])
        earlier = [c for c in calls if c[0] == provider]
        calls.append((provider, view))
        if provider == "glm" and len(earlier) == 1:
            # 一位狼人已提交后第二位遭遇拒绝。服务端原始错误也不能回到网页。
            return httpx.Response(401, json={"error": {"message": secrets[provider]}})
        action = {
            "text": "仅狼队可见的轮次标记"
            if view["phase"] == "night"
            else "根据已公开的信息讨论。",
            "target": next(iter(view["legal_targets"]), None),
        }
        return httpx.Response(
            200,
            json={
                "id": "example",
                "model": payload["model"],
                "object": "chat.completion",
                "created": 1,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": json.dumps(action)},
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    def sdk(**kwargs):
        """按一次推进建立真实 SDK 客户端，同时使用无外网的 HTTP 传输。"""
        transport = httpx.AsyncClient(transport=httpx.MockTransport(respond))
        clients.append(transport)
        return AsyncOpenAI(**kwargs, http_client=transport)

    monkeypatch.setattr(model_client, "AsyncOpenAI", sdk)
    session_db = tmp_path / "db"
    with TestClient(create_app(tmp_path, session_db)) as first:
        unavailable = first.get("/v1/models").json()
        assert [p["available"] for p in unavailable] == [True, False, False]
        assert first.post("/v1/games", json={"provider": "glm"}).status_code == 503
        assert first.get("/v1/games/live").json() == []
        set_models()
        options = first.get("/v1/models").json()
        assert options == [
            {"provider": "local", "model": "scripted", "available": True},
            *[
                {"provider": p, "model": p + "-original", "available": True}
                for p in providers
            ],
        ]
        games = {}
        for p in providers:
            result = first.post(
                "/v1/games", json={"provider": p, "seed": 17, "rag_enabled": p == "glm"}
            )
            assert result.status_code == 201
            games[p] = result.json()["game_id"]
        assert not clients and not calls
        active = first.get("/v1/games/live").json()
        assert {(r["provider"], r["player_model"]) for r in active} == {
            (p, p + "-original") for p in providers
        }
    set_models("changed")
    with TestClient(create_app(tmp_path, session_db)) as restored:
        for p in providers:
            base = "/v1/games/" + games[p]
            opening = restored.get(base + "/state").json()
            assert (
                opening["provider"] == p and opening["player_model"] == p + "-original"
            )
            assert opening["rag_enabled"] == (p == "glm")
            assert [e["kind"] for e in opening["events"]] == ["game_opened"]
            click = {"cursor": opening["cursor"]}
            if p == "glm":
                failed = restored.post(base + "/advance", json=click)
                assert failed.status_code == 502 and secrets[p] not in failed.text
                assert restored.get(base + "/state").json() == opening
                checkpoint = GameStore(session_db).load(games[p])
                assert (
                    len(checkpoint["actions"]) == 1
                    and len(checkpoint["failed_attempts"]) == 1
                )
            state = restored.post(base + "/advance", json=click).json()
            assert [entry["kind"] for entry in state["events"]] == [
                "game_opened",
                "dawn",
            ]
            count = len(calls)
            assert restored.post(base + "/advance", json=click).json() == state
            assert len(calls) == count
            while state["phase"] != "finished":
                step = restored.post(
                    base + "/advance", json={"cursor": state["cursor"]}
                )
                assert step.status_code == 200
                state = step.json()
            metrics = restored.get(base + "/metrics").json()
            assert metrics["provider_calls"] == {
                p + "/" + p + "-original": sum(x[0] == p for x in calls)
            }
            assert metrics["provider"] == p and metrics["rag_enabled"] == (p == "glm")
            checkpoint = GameStore(session_db).load(games[p])
            assert all(
                a["trace"]["rag_enabled"] == (p == "glm") for a in checkpoint["actions"]
            )
            wolves = {r["seat"] for r in checkpoint["players"] if r["role"] == "wolf"}
            villagers = [
                view for who, view in calls if who == p and view["seat"] not in wolves
            ]
            assert villagers and all(
                "wolf_teammates" not in view
                and "仅狼队可见的轮次标记" not in view["history"]
                for view in villagers
            )
            assert all(
                secrets[p] not in json.dumps(body)
                for body in (checkpoint, state, metrics)
            )
        history = restored.get("/v1/games").json()
        assert {(r["provider"], r["player_model"]) for r in history} == {
            (p, p + "-original") for p in providers
        }
    assert all(transport.is_closed for transport in clients)
