"""狼人杀玩家的文本模型客户端，记录实际请求用量和时延。"""

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter

from dotenv import dotenv_values
from openai import AsyncOpenAI

from .schemas import PlayerAction

_PROVIDERS = {
    "glm": ("https://open.bigmodel.cn/api/paas/v4/", "glm-4.6"),
    "deepseek": ("https://api.deepseek.com", "deepseek-flash"),
}
ENV_FILE = Path(__file__).resolve().parents[2] / ".env"


class ModelConfigurationError(ValueError):
    """公开给牌桌的配置错误，消息仅包含提供方和配置项名称。"""


@dataclass(frozen=True)
class ModelConfig:
    """读取一个提供方的连接配置。凭据只留在当前服务进程。"""

    provider: str
    model: str
    base_url: str
    api_key: str = field(repr=False)

    @classmethod
    def from_env(cls, provider: str) -> "ModelConfig":
        """环境变量优先；读取最新根目录 .env，使更换密钥后可以继续原局。"""
        if provider not in _PROVIDERS:
            raise ModelConfigurationError("可选择的模型渠道为 glm、deepseek")
        base, model = _PROVIDERS[provider]
        values = dotenv_values(ENV_FILE)
        prefix = provider.upper()

        def setting(suffix: str) -> str:
            """按提供方读取所需的单个配置项。"""
            key = f"{prefix}_{suffix}"
            return (os.environ.get(key, values.get(key)) or "").strip()

        return cls(
            provider,
            setting("MODEL") or model,
            setting("BASE_URL") or base,
            setting("API_KEY"),
        )

    def require_key(self) -> None:
        """缺少凭据时停止开局或续跑，保留原本选择的渠道。"""
        if not self.api_key:
            raise ModelConfigurationError(
                f"请在项目根目录 .env 中配置 {self.provider.upper()}_API_KEY"
            )


def _parse_action(content: str, call: dict) -> PlayerAction:
    """解析动作。仅给 evidence_ids 数组中形如 E0001 的裸 ID 补 JSON 引号。"""
    repaired = 0
    while True:
        try:
            payload = json.loads(content)
            break
        except json.JSONDecodeError as error:
            # JSON 解析器已证明 pos 在字符串外。仅接受此字段数组中边界完整的 ID。
            prefix = content[: error.pos]
            token = re.match(r"[EH][0-9]{4,}(?=\s*[,\]])", content[error.pos :])
            in_id_array = re.search(
                r'"evidence_ids"\s*:\s*\[\s*(?:"[EH][0-9]{4,}"\s*,\s*)*\Z', prefix
            )
            if repaired >= 12 or not token or not in_id_array:
                raise
            content = (
                prefix + json.dumps(token[0]) + content[error.pos + len(token[0]) :]
            )
            repaired += 1
    if repaired:
        call["normalized_unquoted_evidence_ids"] = repaired
    return PlayerAction.model_validate(payload)


class ModelDecisionError(RuntimeError):
    """模型在有限次数内未返回可用动作，保留真实请求计量用于审计。"""

    def __init__(self, calls: list[dict]):
        """只对外暴露失败类型与测量结果，凭据和服务端响应体不写日志。"""
        self.calls = calls
        self.trace: dict = {}
        super().__init__(
            f"玩家模型请求失败：{calls[-1].get('error_type', 'InvalidAction')}"
        )


class StructuredChatClient:
    """从 GLM 或 DeepSeek 获取一个结构化玩家动作，不读取模型内部推理。"""

    def __init__(self, client: AsyncOpenAI, provider: str, model: str):
        """复用异步 HTTP 连接，同时记录显式选择的模型。"""
        self._client = client
        self.provider = provider
        self.model = model

    @classmethod
    def from_env(
        cls, provider: str = "glm", model: str | None = None
    ) -> "StructuredChatClient":
        """读取仓库根目录配置，环境变量优先；不将凭据传入玩家提示词。"""
        config = ModelConfig.from_env(provider)
        config.require_key()
        selected = model or config.model
        try:
            client = AsyncOpenAI(
                api_key=config.api_key,
                base_url=config.base_url,
                timeout=55,
                max_retries=0,
            )
        except ValueError:
            raise ModelConfigurationError(
                f"请检查 {provider.upper()}_BASE_URL 配置"
            ) from None
        return cls(client, provider, selected)

    async def generate_action(
        self, messages: list[dict], calls: list[dict]
    ) -> PlayerAction:
        """执行一次实际请求。令牌由提供方报告，网络失败时仍保留测得的耗时。"""
        started = perf_counter()
        call = {
            "provider": self.provider,
            "model": self.model,
            "prompt_tokens": None,
            "completion_tokens": None,
            "total_tokens": None,
            "cached_tokens": None,
            "input_message_count": len(messages),
            "success": False,
        }
        calls.append(call)
        try:
            response = await self._client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0.55,
                max_tokens=400,
                response_format={"type": "json_object"},
                extra_body={"thinking": {"type": "disabled"}},
            )
            call["response_id"] = response.id
            call["reported_model"] = response.model
            usage = response.usage
            if usage is not None:
                details = usage.prompt_tokens_details
                cached = getattr(usage, "prompt_cache_hit_tokens", None)
                if cached is None:
                    cached = getattr(details, "cached_tokens", None)
                call.update(
                    prompt_tokens=usage.prompt_tokens,
                    completion_tokens=usage.completion_tokens,
                    total_tokens=usage.total_tokens,
                    cached_tokens=cached,
                )
            if not response.choices:
                raise ValueError("没有返回候选动作")
            content = response.choices[0].message.content or ""
            result = _parse_action(content, call)
            call["success"] = True
            return result
        except Exception as error:
            call["error_type"] = type(error).__name__
            raise
        finally:
            call["latency_ms"] = round((perf_counter() - started) * 1000, 2)

    async def aclose(self) -> None:
        """释放异步 HTTP 连接池。"""
        await self._client.close()
