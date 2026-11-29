"""识别订单意图并抽取槽位，校验消息中的订单号和下单日期。"""

import os
import re
from datetime import date, timedelta
from typing import Literal

from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable, RunnableLambda
from pydantic import BaseModel, ConfigDict


class IntentResult(BaseModel):
    """单轮话语提供的信息。未提供的参数留空，交给工作流继续询问。"""

    model_config = ConfigDict(extra="forbid")
    intent: Literal["query_order", "refund", "invoice", "unknown"] = "unknown"
    order_id: str | None = None
    order_date: date | None = None
    reason: str | None = None
    title: str | None = None


def extract_order_id(text: str) -> str | None:
    """只接受用户原文内连续十位数字，避免把电话或截断编号当成订单号。"""
    match = re.search(r"(?<![0-9])[0-9]{10}(?![0-9])", text)
    return match.group() if match else None


def extract_order_date(text: str, reference_date: date) -> date | None:
    """以请求所在时区的日历日期解释相对日期，保留明确给出的 ISO 日期。"""
    for word, days in (
        ("大前天", 3),
        ("前天", 2),
        ("昨天", 1),
        ("昨晚", 1),
        ("昨日", 1),
        ("今天", 0),
        ("今日", 0),
    ):
        if word in text:
            return reference_date - timedelta(days=days)
    iso = re.search(r"(?<!\d)\d{4}-\d{2}-\d{2}(?!\d)", text)
    calendar = re.search(r"(?:(\d{4})年)?(\d{1,2})月(\d{1,2})(?:日|号)", text)
    try:
        if iso:
            return date.fromisoformat(iso.group())
        if calendar:
            year, month, day = calendar.groups()
            return date(
                int(year) if year else reference_date.year, int(month), int(day)
            )
    except ValueError:
        return None
    return None


def _recognize_local_intent(text: str, model_name: str) -> str:
    """本地教学模型，可离线重现槽位提取和两个模型版本的行为差异。"""
    intent = "unknown"
    if "退款" in text or "退钱" in text:
        intent = "refund"
    elif "发票" in text or "开票" in text:
        intent = "invoice"
    elif any(
        word in text for word in ("订单", "物流", "下的单", "下单", "到哪了", "发货")
    ):
        intent = "query_order"
    elif model_name == "support-v2" and "快递跑哪儿去了" in text:
        intent = "query_order"
    slots = IntentResult(intent=intent, order_id=extract_order_id(text))
    reason = re.search(r"(?:原因(?:是|为)?|因为)\s*[：:]?\s*(.+)", text)
    title = re.search(r"抬头(?:是|为)?\s*[：:]?\s*(.+)", text)
    if reason:
        slots.reason = reason[1].strip(" ，。")
    if title:
        slots.title = title[1].strip(" ，。")
    return slots.model_dump_json()


def create_intent_model(config: dict) -> Runnable:
    """按发布配置创建 LCEL 模型；凭据从环境变量读取，版本清单仅记录变量名称。"""
    provider = config.get("provider", "local")
    if provider == "local":
        name = config.get("model") or "support-v1"
        if name not in ("support-v1", "support-v2"):
            raise ValueError(f"未知的本地模型 {name}")
        return RunnableLambda(
            lambda prompt: _recognize_local_intent(
                prompt.to_messages()[-1].content, name
            )
        )
    from langchain_openai import ChatOpenAI

    endpoints = {
        "openai": "https://api.openai.com/v1",
        "dashscope": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "glm": "https://open.bigmodel.cn/api/paas/v4/",
        "deepseek": "https://api.deepseek.com",
    }
    if provider not in endpoints:
        raise ValueError("模型渠道无效")
    key_name = config.get("api_key_env") or f"{provider.upper()}_API_KEY"
    key = os.getenv(key_name)
    if not key:
        raise ValueError(f"缺少环境变量 {key_name}")
    model = config.get("model") or os.getenv(f"{provider.upper()}_MODEL")
    if not model:
        raise ValueError("缺少模型名称")
    url = config.get("base_url") or os.getenv(
        config.get("base_url_env") or f"{provider.upper()}_BASE_URL"
    )
    return ChatOpenAI(
        model=model,
        api_key=key,
        base_url=url or endpoints[provider],
        timeout=25,
        max_retries=1,
        temperature=0,
    )


class IntentRecognitionService:
    """将提示词、已发布模型与结构化解析器组成一条可测试的 LCEL 链。"""

    def __init__(self, model: Runnable):
        """使用当前发布版本的模型创建意图识别链。"""
        # 模型有时会给出不存在的 ISO 日期。先读 JSON，再用原话与时钟核定日期，最后校验字段。
        parser = JsonOutputParser(pydantic_object=IntentResult)
        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "你是订单客服的意图分析器。当前当地日期为 {today}。"
                    "query_order 包括查询物流和描述下单时间，refund 为退款申请，invoice 为开票。"
                    "只提取当前用户明确提供的订单号、下单时间、退款原因、发票抬头，未知字段留空。"
                    "补充订单号、确认以及单独的退款原因可以返回 unknown。只输出 JSON。\n{schema}",
                ),
                ("human", "{message}"),
            ]
        ).partial(schema=parser.get_format_instructions())
        self.chain = prompt | model | parser

    def recognize_intent(self, message: str, *, reference_date: date) -> IntentResult:
        """用请求的日期解释日历词。十位订单号须能在原话中精确定位。"""
        slots = self.chain.invoke(
            {"message": message, "today": reference_date.isoformat()}
        )
        if not isinstance(slots, dict):
            raise ValueError("模型须返回客服意图 JSON 对象")
        return IntentResult.model_validate(
            {
                **slots,
                "order_id": extract_order_id(message),
                "order_date": extract_order_date(message, reference_date),
            }
        )
