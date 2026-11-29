"""阶段一验收：LCEL 的输入时间与模型配置均可独立替换。"""

from datetime import date

import pytest
from langchain_core.runnables import RunnableLambda

from src.intent_recognition import IntentRecognitionService, create_intent_model


@pytest.fixture
def intent_service():
    return IntentRecognitionService(
        create_intent_model({"provider": "local", "model": "support-v1"})
    )


def test_yesterday_at_month_boundary(intent_service):
    result = intent_service.recognize_intent(
        "我昨天下的单", reference_date=date(2026, 3, 1)
    )
    assert result.intent == "query_order"
    assert result.order_date == date(2026, 2, 28)
    assert result.order_id is None


def test_leap_year_and_order_number(intent_service):
    result = intent_service.recognize_intent(
        "昨天的订单1234567890在哪里", reference_date=date(2024, 3, 1)
    )
    assert result.order_date == date(2024, 2, 29)
    assert result.order_id == "1234567890"


def test_invalid_order_number_is_never_truncated(intent_service):
    assert (
        intent_service.recognize_intent(
            "查订单12345678901", reference_date=date(2026, 3, 1)
        ).order_id
        is None
    )


def test_local_model_release_changes_intent(intent_service):
    message = "我的快递跑哪儿去了"
    assert (
        intent_service.recognize_intent(message, reference_date=date.today()).intent
        == "unknown"
    )
    v2 = IntentRecognitionService(
        create_intent_model({"provider": "local", "model": "support-v2"})
    )
    assert (
        v2.recognize_intent(message, reference_date=date.today()).intent
        == "query_order"
    )


def test_invalid_model_calendar_date_cannot_override_original_words():
    """回放真实模型把 2026 年 3 月 1 日的昨天写成 2 月 29 日的响应。"""
    wrong = RunnableLambda(
        lambda _: '{"intent":"query_order","order_date":"2026-02-29"}'
    )
    service = IntentRecognitionService(wrong)
    today = date(2026, 3, 1)
    assert service.recognize_intent(
        "我昨天下的单", reference_date=today
    ).order_date == date(2026, 2, 28)
    assert service.recognize_intent(
        "查2月28号的订单", reference_date=today
    ).order_date == date(2026, 2, 28)
    assert service.recognize_intent(
        "查2024年2月29日的订单", reference_date=today
    ).order_date == date(2024, 2, 29)
    assert service.recognize_intent("查订单", reference_date=today).order_date is None
