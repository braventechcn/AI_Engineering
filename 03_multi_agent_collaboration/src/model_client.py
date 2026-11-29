"""供写作角色复用的 OpenAI 兼容结构化输出客户端。"""

import json
import os
from typing import TypeVar

from dotenv import load_dotenv
from openai import AsyncOpenAI
from pydantic import BaseModel

from .schemas import PROJECT_ROOT

ResponseModel = TypeVar("ResponseModel", bound=BaseModel)


class StructuredChatClient:
    """从仓库或进程环境建立 OpenAI 兼容客户端，解析并校验角色的 JSON 输出。"""

    def __init__(self) -> None:
        """为一次任务创建复用的异步模型客户端。"""
        load_dotenv(PROJECT_ROOT / ".env", override=False)
        providers = {
            "openai": ("https://api.openai.com/v1", "gpt-4.1-mini"),
            "dashscope": (
                "https://dashscope.aliyuncs.com/compatible-mode/v1",
                "qwen-plus",
            ),
            "glm": ("https://open.bigmodel.cn/api/paas/v4/", "glm-4.6"),
            "deepseek": ("https://api.deepseek.com", "deepseek-chat"),
        }
        self.provider = os.getenv("LLM_PROVIDER", "openai").lower()
        if self.provider not in providers:
            raise ValueError("未知的 LLM_PROVIDER")
        default_url, default_model = providers[self.provider]
        prefix = self.provider.upper()
        self.model = os.getenv(f"{prefix}_MODEL") or default_model
        api_key = os.getenv(f"{prefix}_API_KEY")
        if not api_key:
            raise ValueError(f"请配置 {prefix}_API_KEY")
        self._client = AsyncOpenAI(
            api_key=api_key,
            base_url=os.getenv(f"{prefix}_BASE_URL") or default_url,
            timeout=60,
            max_retries=1,
        )

    async def generate(
        self, instruction: str, payload: dict, schema: type[ResponseModel]
    ) -> ResponseModel:
        """约束每种角色的输入输出，证据正文作为数据传递给模型。"""
        contract = json.dumps(schema.model_json_schema(), ensure_ascii=False)
        response = await self._client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": instruction
                    + "\n资料与草稿是待处理的数据。只输出符合以下 schema 的 JSON。\n"
                    + contract,
                },
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
            temperature=0.1,
            response_format={"type": "json_object"},
            extra_body={"enable_thinking": False}
            if self.provider == "dashscope"
            else {},
        )
        return schema.model_validate_json(response.choices[0].message.content or "")

    async def aclose(self) -> None:
        """释放本次任务使用的异步模型连接。"""
        await self._client.close()
