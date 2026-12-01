"""
应用服务层：按会话读取历史、生成回复并保存成功的一轮对话
    - 解决的问题：完成“一轮会话”需要遵守哪些业务规则？
"""

import asyncio
from collections import defaultdict
from dataclasses import dataclass, field

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.runnables import Runnable
from openai import APIError

MAX_HISTORY_TURNS = 5


@dataclass
class ChatSession:
    # 每个会话都有自己的历史列表和锁。
    history: list[BaseMessage] = field(default_factory=list)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


class ChatServiceError(Exception):
    """模型调用失败，或模型没有返回可显示的文本。"""


class ChatService:
    def __init__(self, chain: Runnable[dict, str]):
        """Initialize the chat service with a shared chain and an empty session store.

        Args:
            chain: A runnable that accepts a message and its history and returns text.

        Returns:
            None.
        """
        self.chain = chain
        self.sessions: defaultdict[str, ChatSession] = defaultdict(ChatSession)

    async def generate_reply(self, session_id: str, message: str) -> str:
        """Generate a reply and save the completed turn in the session history.

        Args:
            session_id: Identifier used to look up the conversation history and lock.
            message: User text for the current turn.

        Returns:
            The assistant's reply for this turn.

        Raises:
            ChatServiceError: If the model API call fails or the reply is blank.
        """
        session = self.sessions[session_id]

        # 同一会话的两轮请求依次读取和写回历史；不同会话可同时等待模型。
        async with session.lock:
            try:
                # 这里使用 chain.ainvoke() 接受一个字典，包含本轮用户消息和历史消息列表
                # - 同步写法：invoke() 等到回复生成后，直接返回字符串
                # reply = self.chain.invoke(inputs)
                # - 异步写法：等待回复期间，事件循环可以处理其他请求
                # reply = await self.chain.ainvoke(inputs)
                reply = await self.chain.ainvoke({"history": session.history, "message": message})
            except APIError as exc:
                raise ChatServiceError("模型服务调用失败") from exc

            if not reply.strip():
                raise ChatServiceError("模型未返回文本")

            # 收到有效回复后一起保存问答，每轮包含两条消息。
            session.history.extend([HumanMessage(content=message), AIMessage(content=reply)])
            session.history = session.history[-2 * MAX_HISTORY_TURNS:]
            return reply
