"""玩家、主持人和回放模块之间交换的结构化记录。"""

from typing import Literal

from pydantic import BaseModel, Field

Role = Literal["villager", "wolf", "seer", "witch", "hunter"]
ActionKind = Literal["night", "seer", "witch", "hunter", "speech", "vote"]
Potion = Literal["heal", "poison", "pass"]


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
    potions: list[Literal["heal", "poison"]] | None = Field(
        default=None, exclude_if=lambda v: v is None
    )
    eliminated_seats: list[int] | None = Field(
        default=None, exclude_if=lambda v: v is None
    )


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

    def witch_options(self) -> dict[str, list[int]]:
        """从本席当夜的药箱通知推导药与目标；空列表的 pass 无需指定目标。"""
        if self.role != "witch" or self.phase != "witch":
            raise ValueError("只有正在行动的女巫可以查询药箱")
        status = next(
            e
            for e in reversed(self.events)
            if e.kind == "witch_status"
            and e.day == self.day
            and e.audience == [self.seat]
        )
        options: dict[str, list[int]] = {"pass": []}
        if (
            "heal" in (status.potions or [])
            and status.target in self.alive
            and status.target != self.seat
        ):
            options["heal"] = [status.target]
        if "poison" in (status.potions or []):
            options["poison"] = list(self.alive)
        return options


class PlayerAction(BaseModel):
    """玩家的发言或行动提案，附允许引用的事件和简短依据。"""

    text: str = Field(default="", max_length=1500)
    target: int | None = None
    potion: Potion | None = Field(default=None, exclude_if=lambda v: v is None)
    evidence_ids: list[str] = Field(default_factory=list, max_length=12)
    reason: str = Field(default="", max_length=500)

    def validate_witch_choice(self, options: dict[str, list[int]]) -> None:
        """用主持人给这一席的可选动作校验药物、剩余库存与目标。"""
        if self.potion not in options:
            raise ValueError("potion 必须是 potion_options 中可用的药物或 pass")
        if self.potion == "pass" and self.target is not None:
            raise ValueError("不用药时 target 应为 null")
        if self.potion != "pass" and self.target not in options[self.potion]:
            raise ValueError("该药不能用于这个目标，请查询 potion_options")


class AgentDecision(BaseModel):
    """行动交由主持人验证，调用记录仅供裁判赛后核查。"""

    action: PlayerAction
    trace: dict = Field(default_factory=dict)
