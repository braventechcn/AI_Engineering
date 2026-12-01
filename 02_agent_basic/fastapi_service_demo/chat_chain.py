"""
模型调用层：构造客服对话的提示词和文本回复链
    - 解决的问题：如何把系统指令、历史消息和本轮用户消息组合成模型输入？如何从模型输出中提取正文？
"""

import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import Runnable
from langchain_openai import ChatOpenAI

ROOT_DIR = Path(__file__).resolve().parents[2]
SYSTEM_PROMPT = "你是智能客服，请用简洁、礼貌的中文回答问题。信息不足时，请向用户确认。"


def model_settings() -> dict[str, str]:
    """
    Load the selected model provider's connection settings.

    Args:
        None.

    Returns:
        A dictionary containing base_url, api_key, and model for LLM_PROVIDER.

    Raises:
        ValueError: If the provider is unsupported or a required setting is empty.
    """
    load_dotenv(ROOT_DIR / ".env")
    provider = os.getenv("LLM_PROVIDER", "openai").strip().lower()
    if provider not in {"openai", "deepseek", "dashscope", "glm"}:
        raise ValueError(f"不支持的模型渠道：{provider}")

    # 地址、密钥和模型名必须来自同一个渠道。
    settings = {}
    for field in ("base_url", "api_key", "model"):
        variable = f"{provider}_{field}".upper()
        value = os.getenv(variable, "").strip()
        if not value:
            raise ValueError(f"请在仓库根目录的 .env 中填写 {variable}")
        settings[field] = value
    return settings


def build_chat_chain() -> Runnable[dict, str]:
    """Build a customer support chain from the prompt, model, and text parser.

    Args:
        None.

    Returns:
        A runnable that accepts a message and optional history in a dictionary
        and produces the assistant's reply as a string when `invoked`.
    """
    
    # Step 1：定义系统指令和消息占位符，构造 Prompt 模板
    # 将历史消息插入系统指令与本轮用户消息之间
    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        MessagesPlaceholder("history", optional=True),
        ("human", "{message}"),
    ])
    # Step 2：创建模型实例
    model = ChatOpenAI(**model_settings(), timeout=30, use_responses_api=False)
    # Step 3：创建输出解析器，然后与前面的 Prompt 和模型组合成一条链
    return prompt | model | StrOutputParser()
