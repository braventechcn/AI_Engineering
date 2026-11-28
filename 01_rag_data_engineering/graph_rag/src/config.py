"""共享路径、模型 JSON 协议与原子发布。"""

import json
from pathlib import Path
from rag_shared.reports import save_json as save_json

from openai import OpenAI
from hybrid_rag.src.config import model_config

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parents[1] / "data" / "hotpotqa_bridge_32"
INDEX = ROOT / "storage" / "hybrid_index"
GRAPH = ROOT / "storage" / "graph.json"
REPORT = ROOT / "reports" / "comparison.json"


class JsonModel:
    """两组共用相同的模型配置和结构化回答接口。"""

    def __init__(self):
        """从项目配置读取模型与凭据；客户端只保存在进程中。"""
        config = model_config()
        self.identity = config.identity
        self.client = OpenAI(
            api_key=config.api_key, base_url=config.base_url, timeout=90, max_retries=2
        )

    def ask(self, system, content):
        """发送不含参考答案的输入，解析模型返回的 JSON 对象。"""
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
