"""写作任务中各角色交换的结构化产物。"""

from pathlib import Path
from typing import Literal, TypedDict

from pydantic import BaseModel, ConfigDict, Field

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CORPUS = PROJECT_ROOT / "data" / "multi_agent_collaboration" / "sources.json"


class Source(BaseModel):
    """研究员实际读取并保存的来源。"""

    id: str = Field(pattern=r"^[A-Za-z0-9_-]+$")
    title: str = Field(min_length=1)
    text: str = Field(min_length=1)
    uri: str = Field(min_length=1)
    origin: str = Field(min_length=1)
    tags: list[str] = Field(default_factory=list)


class ResearchPlan(BaseModel):
    """研究员提交给 MCP 搜索工具的查询。"""

    queries: list[str] = Field(min_length=1, max_length=3)


class Claim(BaseModel):
    """需要审核的一段正文，以及支持这段文字的来源标识。"""

    text: str = Field(min_length=1)
    citations: list[str] = Field(min_length=1)


class Draft(BaseModel):
    """撰稿人产出的标题与分段论述。"""

    title: str = Field(min_length=1)
    claims: list[Claim] = Field(min_length=1, max_length=12)


class Review(BaseModel):
    """审核员给出结论和可操作的退回意见。"""

    decision: Literal["approve", "rewrite", "research"]
    feedback: str = Field(min_length=1)


class EditedArticle(BaseModel):
    """编辑可调整结构和措辞；成稿必须再次核查来源。"""

    model_config = ConfigDict(extra="forbid")
    title: str = Field(min_length=1)
    claims: list[Claim] = Field(min_length=1, max_length=12)


class WritingState(TypedDict):
    """存储在任务数据库中的完整阶段状态，仅在图节点边界提交。"""

    id: str
    topic: str
    status: str
    stage: str
    sources: list[dict]
    draft: dict
    review: dict
    article: str
    events: list[dict]
    error: str
    revisions: int
    model_mode: str
