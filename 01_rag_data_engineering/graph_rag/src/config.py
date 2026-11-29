"""路径与模型配置；配置解析不触发网络请求。"""

import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv
from llama_index.embeddings.openai_like import OpenAILikeEmbedding
from openai import OpenAI

EXPERIMENT = Path(__file__).resolve().parents[1]
# 在课程仓库中使用统一的数据目录，单独复制实验时以实验目录作为根目录。
PROJECT = EXPERIMENT.parent.parent if EXPERIMENT.parent.name == "01_rag_data_engineering" else EXPERIMENT
DATA = PROJECT / "data" / "hotpotqa_bridge_32"
INDEX = EXPERIMENT / "storage" / "hybrid_index"
GRAPH = EXPERIMENT / "storage" / "graph.json"
REPORT = EXPERIMENT / "reports" / "comparison.json"
DEFAULTS = {
    "openai": ("https://api.openai.com/v1", "gpt-4.1-mini", "text-embedding-3-small"),
    "glm": ("https://open.bigmodel.cn/api/paas/v4/", "glm-5.3", "embedding-3"),
    "deepseek": ("https://api.deepseek.com", "deepseek-flash", None),
    "dashscope": ("https://dashscope.aliyuncs.com/compatible-mode/v1", "qwen-plus", "text-embedding-v4"),
}


def digest(value) -> str:
    """
    对可序列化值计算稳定摘要，用于比较配置和标识内容

    Params:
        value: 可序列化为 JSON 的值

    Returns:
        对排序后的 JSON 表示计算的 SHA-256 十六进制字符串
    """
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True)
class ModelConfig:
    """一个模型服务的连接配置及可持久化的身份标识。"""

    provider: str
    model: str
    base_url: str = field(repr=False)
    api_key: str = field(repr=False)

    @property
    def identity(self) -> dict:
        # 服务地址参与兼容性检查，但不将凭据或完整地址写入索引与报告。
        """
        返回可写入报告的模型标识，服务地址仅以哈希值参与比较

        Returns:
            包含 provider、model 和地址摘要 endpoint_hash 的字典
        """
        return {"provider": self.provider, "model": self.model, "endpoint_hash": digest(self.base_url)}


def model_config(embedding=False, provider=None) -> ModelConfig:
    """
    从环境变量和项目 .env 解析生成或向量渠道，验证模型与密钥配置

    Params:
        embedding: 为 True 时读取向量配置，否则读取聊天配置
        provider: 显式指定的渠道，优先于环境变量

    Returns:
        校验后的 ModelConfig，可用于创建客户端
    """
    load_dotenv(PROJECT / ".env", override=False)
    role = "EMBEDDING_PROVIDER" if embedding else "LLM_PROVIDER"
    provider = (provider or os.getenv(role, "openai")).strip().lower()
    if provider not in DEFAULTS:
        raise ValueError(f"{role} 不受支持")
    base, chat, embed = DEFAULTS[provider]
    if embedding and embed is None:
        raise ValueError("当前 DeepSeek 适配器不提供 Embedding，请选择独立向量渠道")
    prefix = provider.upper()
    key = os.getenv(f"{prefix}_API_KEY", "").strip()
    if not key or key.startswith(("your_", "replace_")):
        raise ValueError(f"请在项目根目录 .env 配置 {prefix}_API_KEY")
    model = os.getenv(f"{prefix}_{'EMBEDDING_MODEL' if embedding else 'MODEL'}", "").strip()
    return ModelConfig(provider, model or (embed if embedding else chat),
                       os.getenv(f"{prefix}_BASE_URL", base).strip() or base, key)


def make_embedding(config):
    """
    按配置创建批量文本向量客户端，限定重试次数和请求超时

    Params:
        config: 包含模型名、服务地址和凭据的 ModelConfig

    Returns:
        OpenAILikeEmbedding 实例，批量建库时通过它请求向量
    """
    return OpenAILikeEmbedding(model_name=config.model, api_base=config.base_url,
                              api_key=config.api_key, additional_kwargs={"encoding_format": "float"},
                              embed_batch_size=8, max_retries=1, timeout=45)


class JSONChatClient:
    """调用聊天模型并将回答解码为 JSON，供关系抽取和证据问答使用"""

    def __init__(self):
        """从项目配置读取模型与凭据；客户端只保存在进程中"""
        config = model_config()
        self.identity = config.identity
        self.client = OpenAI(
            api_key=config.api_key, base_url=config.base_url, timeout=90, max_retries=2
        )

    def ask(self, system, content):
        """
        请求模型按任务提示返回 JSON，并解码为 Python 对象

        Params:
            system: 关系抽取或短答案生成约定
            content: 本批候选原句，或编号证据和问题

        Returns:
            从模型首个回答中解析出的 JSON，由对应调用方校验字段
        """
        extra = (
            {"enable_thinking": False}
            if self.identity["provider"] == "dashscope"
            else {}
        )
        result = self.client.chat.completions.create(
            model=self.identity["model"],
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": content},
            ],
            temperature=0,
            response_format={"type": "json_object"},
            extra_body=extra,
            max_tokens=1400,
        )
        return json.loads(result.choices[0].message.content)
