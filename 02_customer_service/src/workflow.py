"""订单客服的 LangGraph 单轮流程。每轮的状态、工具写入和响应在同一事务中提交。"""

import json
import re
import sqlite3
from dataclasses import dataclass
from datetime import date, datetime
from threading import Lock
from typing import TypedDict
from zoneinfo import ZoneInfo

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime

from .intent_recognition import IntentResult, extract_order_id
from .orders import OrderStore
from .releases import ReleaseManager, ServiceRelease

BUSINESS_TZ = ZoneInfo("Asia/Shanghai")
CONFIRM = {"确认", "是", "同意", "确认退款", "确认申请", "确定", "是的"}
CANCEL = {"取消", "否", "不退了", "取消退款", "不申请", "不用了", "算了"}


class ConversationState(TypedDict, total=False):
    """流转和持久化的业务字段；工具客户端和数据库连接只存在于本轮运行上下文。"""

    message: str
    intent_result: IntentResult
    stage: str
    intent: str
    slots: dict
    action: str
    reply: str
    tool_result: dict | None


@dataclass
class TurnContext:
    """由单次图调用提供的依赖，供所有节点共享。"""

    release: ServiceRelease
    connection: sqlite3.Connection
    user_id: str
    reference_date: date


class CustomerServiceWorkflow:
    """编排补参、查物流和业务办理，按会话绑定运行版本，按请求编号去重。"""

    def __init__(self, store: OrderStore, clock=None):
        """编译单轮处理图，每个会话的并发消息按序进入工作流。"""
        self.store = store
        self.clock = clock or (lambda: datetime.now(BUSINESS_TZ))
        self._locks = [Lock() for _ in range(64)]
        builder = StateGraph(ConversationState, context_schema=TurnContext)
        builder.add_node("recognize_intent", self._recognize_intent)
        builder.add_node("collect_slots", self._collect_slots)
        builder.add_node("lookup_order", self._lookup_order)
        builder.add_node("handle_refund", self._handle_refund)
        builder.add_node("handle_invoice", self._handle_invoice)
        builder.add_edge(START, "recognize_intent")
        builder.add_edge("recognize_intent", "collect_slots")
        builder.add_conditional_edges(
            "collect_slots",
            lambda state: state["action"],
            {"lookup": "lookup_order", "reply": END},
        )
        builder.add_conditional_edges(
            "lookup_order",
            lambda state: state["action"],
            {"refund": "handle_refund", "invoice": "handle_invoice", "reply": END},
        )
        builder.add_edge("handle_refund", END)
        builder.add_edge("handle_invoice", END)
        self.graph = builder.compile()

    @staticmethod
    def _initial_state():
        """新会话没有历史槽位，首条消息决定办理事项。"""
        return {"stage": "start", "intent": "unknown", "slots": {}}

    def create_session(self, session_id: str, user_id: str, runtime_version: str):
        """首次建会话时固定用户和版本；重复创建已有会话保留原绑定。"""
        with self.store.connection() as db, db:
            db.execute(
                "INSERT OR IGNORE INTO sessions VALUES (?,?,?,?)",
                (
                    session_id,
                    user_id,
                    runtime_version,
                    json.dumps(self._initial_state()),
                ),
            )
            row = db.execute(
                "SELECT * FROM sessions WHERE session_id=?", (session_id,)
            ).fetchone()
            if row["user_id"] != user_id:
                raise PermissionError("会话不属于当前用户")
            return dict(
                session_id=session_id,
                user_id=user_id,
                runtime_version=row["runtime_version"],
            )

    def get_session(self, session_id: str):
        """读取已提交的状态和可显示的历史消息，未知 ID 返回 None。"""
        with self.store.connection() as db:
            session = db.execute(
                "SELECT * FROM sessions WHERE session_id=?", (session_id,)
            ).fetchone()
            if session is None:
                return None
            messages = []
            for row in db.execute(
                "SELECT message,result FROM turns WHERE session_id=? ORDER BY rowid",
                (session_id,),
            ):
                messages.extend(
                    [
                        dict(role="user", content=row["message"]),
                        dict(
                            role="assistant", content=json.loads(row["result"])["reply"]
                        ),
                    ]
                )
            return {
                **dict(session),
                "state": json.loads(session["state"]),
                "messages": messages,
            }

    def get_session_version(self, session_id: str, user_id: str):
        """返回用户会话正在使用的模型及插件版本。"""
        with self.store.connection() as db:
            row = db.execute(
                "SELECT runtime_version FROM sessions WHERE session_id=? AND user_id=?",
                (session_id, user_id),
            ).fetchone()
            return row[0] if row else None

    def handle_message(
        self,
        session_id: str,
        user_id: str,
        message: str,
        *,
        release_manager: ReleaseManager,
        request_id: str,
    ):
        """处理一条消息，重复请求返回原响应；工具和会话状态共同提交或回滚。"""
        if not message.strip() or not request_id.strip():
            raise ValueError("消息和请求编号不能为空")
        with (
            self._locks[hash(session_id) % len(self._locks)],
            self.store.connection() as db,
            db,
        ):
            session = db.execute(
                "SELECT * FROM sessions WHERE session_id=?", (session_id,)
            ).fetchone()
            if session is None:
                self.create_session(
                    session_id, user_id, release_manager.current.version
                )
                session = db.execute(
                    "SELECT * FROM sessions WHERE session_id=?", (session_id,)
                ).fetchone()
            if session["user_id"] != user_id:
                raise PermissionError("会话不属于当前用户")
            cached = db.execute(
                "SELECT message,result FROM turns WHERE session_id=? AND request_id=?",
                (session_id, request_id),
            ).fetchone()
            if cached:
                if cached["message"] != message:
                    raise ValueError("请求编号已被另一条消息使用")
                return json.loads(cached["result"])
            release = release_manager.get_release(session["runtime_version"])
            now = self.clock()
            if isinstance(now, datetime):
                now = now.astimezone(BUSINESS_TZ).date() if now.tzinfo else now.date()
            context = TurnContext(release, db, user_id, now)
            state = self.graph.invoke(
                {**json.loads(session["state"]), "message": message.strip()},
                context=context,
            )
            persisted = {key: state[key] for key in ("stage", "intent", "slots")}
            result = {
                **persisted,
                "session_id": session_id,
                "runtime_version": release.version,
                "reply": state["reply"],
                "tool_result": state.get("tool_result"),
            }
            db.execute(
                "UPDATE sessions SET state=? WHERE session_id=?",
                (json.dumps(persisted, ensure_ascii=False), session_id),
            )
            db.execute(
                "INSERT INTO turns VALUES (?,?,?,?)",
                (
                    session_id,
                    request_id,
                    message,
                    json.dumps(result, ensure_ascii=False),
                ),
            )
            return result

    def _recognize_intent(
        self, state: ConversationState, runtime: Runtime[TurnContext]
    ):
        """已知的确认或纯订单号可直接补参，其余话语送入 LCEL 链分析。"""
        text = state["message"]
        if text.strip(" 。！!") in CONFIRM | CANCEL or text.isdecimal():
            intent_result = IntentResult(order_id=extract_order_id(text))
        else:
            intent_result = runtime.context.release.intent_service.recognize_intent(
                text, reference_date=runtime.context.reference_date
            )
        return {"intent_result": intent_result, "tool_result": None}

    def _collect_slots(self, state: ConversationState, runtime: Runtime[TurnContext]):
        """延续未完成意图，询问缺失参数；参数齐全后才进入订单工具。"""
        intent_result, previous, stage = (
            state["intent_result"],
            state["intent"],
            state["stage"],
        )
        text = state["message"].strip(" 。！!")
        if text in CANCEL:
            return dict(
                action="reply",
                stage="completed",
                intent="unknown",
                slots={},
                reply="已结束本次办理。",
            )
        if intent_result.intent == "unknown" and stage in ("start", "completed"):
            return dict(
                action="reply",
                stage="completed",
                intent="unknown",
                slots={},
                reply="可以为您查订单物流、申请退款或开发票，请说明要办理的事项。",
            )
        intent = intent_result.intent if intent_result.intent != "unknown" else previous
        same_task = previous == intent and stage not in ("start", "completed")
        slots = dict(state["slots"]) if same_task else {}
        if not same_task and any(
            word in text for word in ("这单", "这笔", "该订单", "刚才的订单")
        ):
            if prior := state["slots"].get("order_id"):
                slots["order_id"] = prior
        if intent_result.order_id:
            slots["order_id"] = intent_result.order_id
        if intent_result.order_date:
            slots["order_date"] = intent_result.order_date.isoformat()
        if intent_result.reason and intent_result.reason in text:
            slots["reason"] = intent_result.reason
        if intent_result.title and intent_result.title in text:
            slots["title"] = intent_result.title
        if (
            same_task
            and stage in ("await_reason", "await_title")
            and intent_result.intent == "unknown"
            and not intent_result.order_id
            and text not in CONFIRM
        ):
            slots["reason" if stage == "await_reason" else "title"] = text
        output = dict(intent=intent, slots=slots, action="reply")
        if intent == "invoice" and runtime.context.release.invoice_plugin is None:
            return {
                **output,
                "stage": "completed",
                "reply": "当前会话版本尚未启用开票服务。",
            }
        if not slots.get("order_id"):
            date_hint = (
                f"您提到的下单日期是 {slots['order_date']}。"
                if slots.get("order_date")
                else ""
            )
            hint = (
                "订单号格式有误。"
                if re.search(r"\d", text) and not intent_result.order_date
                else ""
            )
            return {
                **output,
                "stage": "await_order",
                "reply": date_hint + hint + "请提供十位数字订单号。",
            }
        return {**output, "action": "lookup"}

    def _lookup_order(self, state: ConversationState, runtime: Runtime[TurnContext]):
        """从订单服务读取状态与物流，校验归属后再交给相应业务节点。"""
        ctx = runtime.context
        order = self.store.query_order(
            ctx.connection, ctx.user_id, state["slots"]["order_id"]
        )
        if not order:
            slots = dict(state["slots"])
            del slots["order_id"]
            return dict(
                action="reply",
                stage="await_order",
                slots=slots,
                reply="未找到您名下的这笔订单，请核对订单号。",
            )
        if state["intent"] == "query_order":
            return dict(
                action="reply",
                stage="completed",
                tool_result=order,
                reply=f"订单 {order['order_id']} 于 {order['ordered_on']} 下单，当前{order['status']}。物流：{order['logistics']}。",
            )
        if order["status"] == "已取消":
            return dict(
                action="reply",
                stage="completed",
                reply="该订单已取消，无法办理本次申请。",
            )
        return {"action": state["intent"]}

    def _handle_refund(self, state: ConversationState, runtime: Runtime[TurnContext]):
        """分两轮取得原因和确认；确认前只读取订单。"""
        slots = state["slots"]
        if not slots.get("reason"):
            return dict(stage="await_reason", reply="请说明退款原因。")
        if (
            state["stage"] != "await_confirmation"
            or state["message"].strip(" 。！!") not in CONFIRM
        ):
            return dict(
                stage="await_confirmation",
                reply=f"订单 {slots['order_id']} 的退款原因是“{slots['reason']}”。请回复“确认退款”或“取消”。",
            )
        record = self.store.submit_refund(
            runtime.context.connection,
            runtime.context.user_id,
            slots["order_id"],
            slots["reason"],
        )
        return dict(
            stage="completed",
            tool_result=record,
            reply=f"退款申请已受理，申请号 {record['refund_id']}，状态为{record['status']}。",
        )

    def _handle_invoice(self, state: ConversationState, runtime: Runtime[TurnContext]):
        """取得抬头后，通过会话绑定的插件开票，并持久化票据编号。"""
        slots, ctx = state["slots"], runtime.context
        if not slots.get("title"):
            return dict(stage="await_title", reply="请提供发票抬头。")
        try:
            record = self.store.issue_invoice(
                ctx.connection,
                ctx.user_id,
                slots["order_id"],
                slots["title"],
                ctx.release.issue_invoice,
            )
        except ValueError as exc:
            return dict(stage="completed", reply=str(exc))
        return dict(
            stage="completed",
            tool_result=record,
            reply=f"已为“{record['title']}”开具发票，发票编号 {record['invoice_id']}。",
        )
