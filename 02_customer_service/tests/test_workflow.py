"""阶段二验收。运行实际的 LangGraph、SQLite 和本地模型，固定演示时间。"""

import json
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from unittest.mock import patch
from uuid import uuid4

import pytest

from scripts.seed_data import generate_orders
from src.orders import OrderStore
from src.releases import ReleaseManager
from src.workflow import CustomerServiceWorkflow


@pytest.fixture
def customer_workflow(tmp_path):
    seed = tmp_path / "orders.json"
    seed.write_text(json.dumps(generate_orders(date(2026, 3, 1))))
    store = OrderStore(tmp_path / "service.sqlite", seed)
    service = CustomerServiceWorkflow(store, clock=lambda: date(2026, 3, 1))
    release_manager = ReleaseManager(tmp_path / "releases")
    release_manager.reload()
    return store, service, release_manager, seed


def send(service, release_manager, message, *, user="demo-user", session="a", uid=None):
    return service.handle_message(
        session,
        user,
        message,
        release_manager=release_manager,
        request_id=uid or uuid4().hex,
    )


def test_yesterday_to_shipping_and_restart(customer_workflow):
    store, service, release_manager, seed = customer_workflow
    first = send(service, release_manager, "我昨天下的单")
    assert (
        first["stage"] == "await_order" and first["slots"]["order_date"] == "2026-02-28"
    )
    assert first["tool_result"] is None
    reopened = CustomerServiceWorkflow(OrderStore(store.path, seed))
    second = send(reopened, release_manager, "1234567890")
    assert second["stage"] == "completed"
    assert second["tool_result"]["order_id"] == "1234567890"
    assert "已到苏州分拨中心" in second["reply"]
    assert "2026-02-28" in second["reply"]
    assert (
        reopened.get_session("a")["runtime_version"] == release_manager.current.version
    )


def test_fresh_number_and_customer_isolation(customer_workflow):
    _, service, release_manager, _ = customer_workflow
    send(service, release_manager, "查订单")
    invalid = send(service, release_manager, "123")
    assert invalid["stage"] == "await_order" and "格式有误" in invalid["reply"]
    foreign = send(service, release_manager, "2234567890")
    assert foreign["stage"] == "await_order" and foreign["tool_result"] is None
    with pytest.raises(PermissionError):
        send(service, release_manager, "1234567890", user="other-user")
    assert (
        send(
            service,
            release_manager,
            "我的订单2234567890",
            user="other-user",
            session="b",
        )["tool_result"]["user_id"]
        == "other-user"
    )


def test_refund_confirmation_replay_persists_once(customer_workflow):
    store, service, release_manager, _ = customer_workflow
    assert send(service, release_manager, "想申请退款")["stage"] == "await_order"
    assert send(service, release_manager, "1234567891")["stage"] == "await_reason"
    assert send(service, release_manager, "买重复了")["stage"] == "await_confirmation"
    with store.connection() as db:
        assert db.execute("SELECT count(*) FROM refunds").fetchone()[0] == 0
    with ThreadPoolExecutor(2) as workers:
        results = list(
            workers.map(
                lambda _: send(service, release_manager, "确认退款", uid="operation-1"),
                range(2),
            )
        )
    assert results[0] == results[1]
    assert results[0]["tool_result"]["status"] == "待审核"
    with pytest.raises(ValueError):
        send(service, release_manager, "取消", uid="operation-1")
    with store.connection() as db:
        assert db.execute("SELECT count(*) FROM refunds").fetchone()[0] == 1


def test_refund_cancel_keeps_order_unmodified(customer_workflow):
    store, service, release_manager, _ = customer_workflow
    assert (
        send(service, release_manager, "订单1234567891申请退款，因为买重复了")["stage"]
        == "await_confirmation"
    )
    assert send(service, release_manager, "取消")["stage"] == "completed"
    with store.connection() as db:
        assert db.execute("SELECT count(*) FROM refunds").fetchone()[0] == 0


def test_lookup_cache_ttl_and_retry_bound(customer_workflow):
    store, _, _, _ = customer_workflow
    ticks = [0]
    store._time = lambda: ticks[0]
    with store.connection() as db:
        original = store._read_order(db, "demo-user", "1234567890")
        with patch.object(
            store, "_read_order", side_effect=[TimeoutError(), original, original]
        ) as read:
            assert store.query_order(db, "demo-user", "1234567890") == original
            ticks[0] = 299
            assert store.query_order(db, "demo-user", "1234567890") == original
            assert read.call_count == 2
            ticks[0] = 300
            assert store.query_order(db, "demo-user", "1234567890") == original
            assert read.call_count == 3
        with (
            patch.object(store, "_read_order", side_effect=ConnectionError()) as read,
            pytest.raises(ConnectionError),
        ):
            store.query_order(db, "other-user", "2234567890")
        assert read.call_count == 4
        assert store.tool_metrics()["query_order"] == {"calls": 4, "failures": 1}
