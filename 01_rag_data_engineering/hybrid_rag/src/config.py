"""
路径与模型配置；配置解析不触发网络请求
"""

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv
from llama_index.embeddings.openai_like import OpenAILikeEmbedding
from llama_index.llms.openai_like import OpenAILike

from .utils import digest

EXPERIMENT = Path(__file__).resolve().parents[1]
# 在课程仓库中使用统一的数据目录，单独复制实验时以实验目录作为根目录。
PROJECT = EXPERIMENT.parent.parent if EXPERIMENT.parent.name == "01_rag_data_engineering" else EXPERIMENT
DATA = PROJECT / "data" / "huawei_xiaoyi"
INDEX_DIR = EXPERIMENT / "storage" / "knowledge_base"
REPORTS = EXPERIMENT / "reports"
DEFAULTS = {
    "openai": ("https://api.openai.com/v1", "gpt-4.1-mini", "text-embedding-3-small"),
    "glm": ("https://open.bigmodel.cn/api/paas/v4/", "glm-5.3", "embedding-3"),
    "deepseek": ("https://api.deepseek.com", "deepseek-flash", None),
    "dashscope": ("https://dashscope.aliyuncs.com/compatible-mode/v1", "qwen-plus", "text-embedding-v4"),
}


@dataclass(frozen=True)
class ModelConfig:
    """一个模型服务的连接配置及可持久化的身份标识。"""

    provider: str
    model: str
    base_url: str = field(repr=False)
    api_key: str = field(repr=False)

    @property
    def identity(self) -> dict:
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


def make_llm(config):
    """
    创建用于证据问答的聊天客户端，使用确定的温度和输出预算

    Params:
        config: 包含模型名、服务地址和凭据的 ModelConfig

    Returns:
        OpenAILike 聊天客户端
    """
    kwargs = {"extra_body": {"enable_thinking": False}} if config.provider == "dashscope" else {}
    return OpenAILike(model=config.model, api_base=config.base_url, api_key=config.api_key,
                     is_chat_model=True, is_function_calling_model=False, temperature=0,
                     context_window=32768, max_tokens=1200, max_retries=1, timeout=90,
                     additional_kwargs=kwargs)
