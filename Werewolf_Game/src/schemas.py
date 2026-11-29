"""玩家、主持人和回放模块之间交换的结构化记录。"""

from typing import Literal

from pydantic import BaseModel, Field

Role = Literal["villager", "wolf"]
ActionKind = Literal["night", "speech", "vote"]


class GameEvent(BaseModel):
    """可观察的事件。audience 为空值时公开，列表仅授权指定席位读取。"""

    id: str
    day: int
    phase: str
    kind: str
    text: str
    actor: int | None = None
    target: int | None = None
    audience: list[int] | None = None
    evidence_ids: list[str] = Field(default_factory=list)


class PlayerView(BaseModel):
    """某个席位在本次决策之前已获得的信息。"""

    game_id: str
    seat: int
    role: Role
    personality: str
    wolf_teammates: list[int]
    alive: list[int]
    day: int
    phase: str
    events: list[GameEvent]


class PlayerAction(BaseModel):
    """玩家的发言或行动提案，附允许引用的事件和简短依据。"""

    text: str = Field(default="", max_length=1500)
    target: int | None = None
    evidence_ids: list[str] = Field(default_factory=list, max_length=12)
    reason: str = Field(default="", max_length=500)


class AgentDecision(BaseModel):
    """行动交由主持人验证，调用记录仅供裁判赛后核查。"""

    action: PlayerAction
    trace: dict = Field(default_factory=dict)
