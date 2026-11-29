"""真实模型/插件发布、会话固定版本、恢复与回滚的阶段三验收测试。"""

import json
from datetime import date
from time import monotonic, sleep

import pytest
from fastapi.testclient import TestClient

from api import create_app
from src.releases import ReleaseManager


def deploy(path, name="support-v2", plugin="invoice.py"):
    """使用原子文件替换模拟管理员发布新的模型和插件配置。"""
    staging = path.with_name("runtime.new")
    staging.write_text(
        json.dumps(
            {"model": {"provider": "local", "model": name}, "invoice_plugin": plugin}
        ),
        encoding="utf-8",
    )
    staging.replace(path)


def wait_for(check):
    """等待监听器完成一次真实文件加载，超时保留最后一次条件值。"""
    deadline = monotonic() + 5
    while monotonic() < deadline:
        value = check()
        if value:
            return value
        sleep(0.03)
    pytest.fail("后台发布未达到预期状态")


def test_auto_reload_changes_model_and_plugin_while_prior_code_survives(tmp_path):
    """分别改变模型与插件源码，核对旧版本对象行为、自动降级和持久回滚。"""
    manager = ReleaseManager(tmp_path, 0.05)
    manager.start()
    try:
        first = manager.current
        phrase = "我的快递跑哪儿去了"
        today = date(2026, 3, 1)
        assert (
            first.intent_service.recognize_intent(phrase, reference_date=today).intent
            == "unknown"
        )
        deploy(manager.config_file)
        wait_for(lambda: manager.current.version != first.version)
        second = manager.current
        assert (
            second.intent_service.recognize_intent(phrase, reference_date=today).intent
            == "query_order"
        )
        order = {"order_id": "1234567890", "amount_cents": 12900}
        assert second.issue_invoice(order, "测试单位")["kind"] == "电子普通发票"

        plugin = manager.plugin_dir / "invoice.py"
        source = plugin.read_text(encoding="utf-8")
        plugin.write_text(
            source.replace("电子普通发票", "数电普通发票"), encoding="utf-8"
        )
        wait_for(lambda: manager.current.version != second.version)
        third = manager.current
        assert third.issue_invoice(order, "测试单位")["kind"] == "数电普通发票"
        assert second.issue_invoice(order, "测试单位")["kind"] == "电子普通发票"
        with pytest.raises(ValueError, match="未启用"):
            first.issue_invoice(order, "测试单位")

        saved = plugin.read_bytes()
        plugin.write_text("def issue_invoice(:", encoding="utf-8")
        wait_for(lambda: manager.status()["last_error"])
        assert manager.current.version == third.version
        assert (
            manager.current.issue_invoice(order, "测试单位")["kind"] == "数电普通发票"
        )

        plugin.write_bytes(saved)
        deploy(manager.config_file, "unavailable-model")
        before = manager.status()["reload_errors"]
        wait_for(lambda: manager.status()["reload_errors"] > before)
        assert manager.current.version == third.version
        deploy(manager.config_file)
        wait_for(lambda: not manager.status()["last_error"])
        assert manager.rollback(second.version) == second.version
    finally:
        manager.close()
    restarted = ReleaseManager(tmp_path, 0.05)
    restarted.start()
    try:
        assert restarted.current.version == second.version
        assert (
            restarted.get_release(third.version).issue_invoice(order, "测试单位")[
                "kind"
            ]
            == "数电普通发票"
        )
        assert (
            restarted.current.issue_invoice(order, "测试单位")["kind"] == "电子普通发票"
        )
    finally:
        restarted.close()


def test_pinned_refund_and_new_invoice_across_restart(tmp_path):
    """重启后继续 v1 未完成退款、在 v2 开票，并验证重复消息只产生一张票据。"""
    data = tmp_path / "data"
    data.mkdir()
    order_id = "1234567890"
    (data / "orders.json").write_text(
        json.dumps(
            [
                {
                    "order_id": order_id,
                    "user_id": "demo-user",
                    "ordered_on": "2026-02-28",
                    "status": "待发货",
                    "amount_cents": 3500,
                    "logistics": "等待揽收",
                    "items": ["资料册"],
                }
            ]
        ),
        encoding="utf-8",
    )
    storage = tmp_path / "storage"

    def send(client, session, text, key):
        response = client.post(
            f"/v1/sessions/{session}/messages", json={"text": text, "request_id": key}
        )
        assert response.status_code == 200, response.text
        return response.json()

    with TestClient(create_app(data, storage, 0.05)) as client:
        assert client.get("/health").json()["status"] == "ok"
        started = client.post("/v1/sessions", json={}).json()
        a, v1 = started["session_id"], started["runtime_version"]
        result = send(client, a, f"给订单{order_id}申请退款，原因是重复购买", "a1")
        assert result["stage"] == "await_confirmation", result
        deploy(storage / "runtime.json")
        v2 = wait_for(
            lambda: (
                v
                if (v := client.get("/v1/runtime").json()["active_version"]) != v1
                else None
            )
        )
        created = client.post("/v1/sessions", json={}).json()
        b = created["session_id"]
        assert created["runtime_version"] == v2
        assert client.get(f"/v1/sessions/{a}").json()["runtime_version"] == v1

    # 进程重启时配置损坏，仍能从已发布档案恢复两条旧会话。
    deploy(storage / "runtime.json", "unavailable-model")
    with TestClient(create_app(data, storage, 0.05)) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "degraded"
        assert health.json()["active_version"] == v2
        assert client.post("/v1/runtime/reload").status_code == 422
        approved = send(client, a, "确认", "a2")
        assert approved["runtime_version"] == v1
        assert approved["tool_result"]["refund_id"]
        assert send(client, a, "确认", "a2") == approved
        invoice = send(client, b, f"订单{order_id}开发票，抬头是青禾", "b1")
        assert invoice["runtime_version"] == v2
        assert invoice["tool_result"]["invoice_id"]
        assert invoice["tool_result"]["title"] == "青禾"
        assert invoice["tool_result"]["amount_cents"] == 3500
        assert send(client, b, f"订单{order_id}开发票，抬头是青禾", "b1") == invoice
        assert client.get("/v1/metrics").json()["message_requests"] == 4
        assert (
            client.post("/v1/runtime/rollback", json={"version": v1}).status_code == 200
        )
        assert client.post("/v1/sessions", json={}).json()["runtime_version"] == v1
        assert client.get(f"/v1/sessions/{b}").json()["runtime_version"] == v2
