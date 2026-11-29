"""AutoGen Core 的玩家、主持人和可核验的定向消息收据。"""

from copy import deepcopy
from dataclasses import dataclass
from typing import Protocol

from autogen_core import AgentId, MessageContext, RoutedAgent, message_handler
from pydantic import BaseModel

from .moderator import Moderator
from .schemas import ActionKind, AgentDecision, GameEvent, PlayerView, Role


class DecisionMaker(Protocol):
    """在某个座位的收件箱和身份卡上生成行动。"""

    async def decide(
        self, view: PlayerView, kind: ActionKind, legal_targets: list[int]
    ) -> AgentDecision:
        """只使用已授权的信息与当前可选目标。"""
        ...


class Turn(BaseModel):
    """一次消息所属的结算时刻。复投与初投有不同的 ballot_round。"""

    day: int
    phase: str
    ballot_round: int | None
    action_id: str | None


class Observation(BaseModel):
    """发送给有权接收该事件的座位。"""

    turn: Turn
    event: GameEvent


class RequestAction(BaseModel):
    """只含当前公知局面和本席合法目标，历史由收件方自己维护。"""

    turn: Turn
    alive: list[int]
    legal_targets: list[int]


class SubmitAction(BaseModel):
    """玩家直接发往主持人的提案。投票接收时保持密封。"""

    request: RequestAction
    view: PlayerView
    decision: AgentDecision
    request_receipt: dict


class AdvanceGame(BaseModel):
    """驱动主持人完成一次玩家行动或一次规则结算。"""


@dataclass(frozen=True)
class RoleCard:
    """一个玩家的固定私有资料，仅在该座位的代理实例中初始化。"""

    seat: int
    role: Role
    personality: str
    wolf_teammates: list[int]


def player_id(seat: int, game_id: str) -> AgentId:
    """AutoGen 地址由座位类型和唯一对局键组成。"""
    return AgentId(f"player_{seat}", game_id)


def _receipt(
    ctx: MessageContext,
    receiver: AgentId,
    turn: Turn,
    message_type: str,
    payload: dict,
    event_id: str | None = None,
) -> dict:
    """在接收处理器内取实际收发端地址，留存该次投递的内容与时刻。"""
    if ctx.sender is None:
        raise ValueError("座位消息必须具有发送者")
    return {
        "sender": ctx.sender.type.replace("player_", "player:"),
        "recipient": receiver.type.replace("player_", "player:"),
        "message_type": message_type,
        "day": turn.day,
        "phase": turn.phase,
        "ballot_round": turn.ballot_round,
        "action_id": turn.action_id,
        "event_id": event_id,
        "payload": payload,
    }


class SeatAgent(RoutedAgent):
    """独立的 AutoGen 收件端，持有自己的身份卡和已经接收的事件。"""

    def __init__(self, card: RoleCard, agent: DecisionMaker, history: list[GameEvent]):
        """重启时从本席已提交的事件回执恢复收件箱。"""
        super().__init__(f"狼人杀 {card.seat} 号玩家")
        self.card = card
        self.agent = agent
        self.inbox = list(history)
        self.moderator = AgentId("moderator", self.id.key)

    @message_handler
    async def observe(self, message: Observation, ctx: MessageContext) -> dict:
        """接受主持人授权给本席的事件，返回接收回执。"""
        event = message.event
        if ctx.sender != self.moderator or (
            event.audience is not None and self.card.seat not in event.audience
        ):
            raise PermissionError("该席位不能接收此事件")
        self.inbox.append(event.model_copy(deep=True))
        return _receipt(
            ctx, self.id, message.turn, "observation", event.model_dump(), event.id
        )

    @message_handler
    async def act(self, message: RequestAction, ctx: MessageContext) -> None:
        """从座位本地收件箱构造模型视图，行动只交给主持人。"""
        if ctx.sender != self.moderator:
            raise PermissionError("只有主持人可以请求行动")
        turn = message.turn
        alive = self.card.seat in message.alive
        if turn.phase == "hunter":
            if self.card.role != "hunter" or alive:
                raise PermissionError("只有主持人指定的出局猎人能执行离场行动")
        elif not alive:
            raise PermissionError("出局席位不能参与常规行动")
        view = PlayerView(
            game_id=self.id.key,
            seat=self.card.seat,
            role=self.card.role,
            personality=self.card.personality,
            wolf_teammates=list(self.card.wolf_teammates),
            alive=list(message.alive),
            day=turn.day,
            phase=turn.phase,
            events=[event.model_copy(deep=True) for event in self.inbox],
        )
        receipt = _receipt(
            ctx,
            self.id,
            turn,
            "request_action",
            {
                "alive": list(message.alive),
                "legal_targets": list(message.legal_targets),
                "inbox_event_ids": [e.id for e in view.events],
            },
        )
        try:
            decision = await self.agent.decide(
                view, turn.phase, list(message.legal_targets)
            )
        except Exception as error:
            # 保留真实 SDK 请求和失败时的本席视角；异常仅回给主持人。
            error.request_receipt = receipt
            error.player_view = view
            raise
        await self.send_message(
            SubmitAction(
                request=message, view=view, decision=decision, request_receipt=receipt
            ),
            self.moderator,
        )


class ModeratorAgent(RoutedAgent):
    """负责发起私有行动请求、接收密封提案及投递已结算的观察。"""

    def __init__(self, game: dict):
        """本代理独占这一局的完整状态，玩家只通过 AutoGen 消息接收信息。"""
        super().__init__("狼人杀主持人")
        self.game = game
        self.request: RequestAction | None = None
        self.submission: SubmitAction | None = None

    def _append_receipt(self, receipt: dict) -> None:
        """为经接收端确认的投递设置严格递增的顺序号。"""
        log = self.game["deliveries"]
        log.append({"sequence": len(log) + 1, **receipt})

    async def _deliver_events(
        self, offset: int, turn: Turn, participants: list[int]
    ) -> None:
        """对每名合格的存活玩家定向投递。完成所有接收确认后主持人才推进阶段。"""
        for data in self.game["events"][offset:]:
            event = GameEvent.model_validate(data)
            for seat in participants:
                if event.audience is None or seat in event.audience:
                    received = await self.send_message(
                        Observation(turn=turn, event=event),
                        player_id(seat, self.id.key),
                    )
                    self._append_receipt(received)

    @message_handler
    async def receive_action(self, message: SubmitAction, ctx: MessageContext) -> None:
        """验明来源后收存一次提案。其余玩家在计票前收不到他人的选票。"""
        seat = message.view.seat
        if (
            ctx.sender != player_id(seat, self.id.key)
            or self.request != message.request
            or self.submission is not None
            or seat != Moderator.next_player(self.game, message.request.turn.phase)[0]
        ):
            raise PermissionError("未受邀座位或重复行动")
        self.submission = message
        self._append_receipt(message.request_receipt)
        kind = (
            "sealed_ballot" if message.request.turn.phase == "vote" else "submit_action"
        )
        self._append_receipt(
            _receipt(
                ctx,
                self.id,
                message.request.turn,
                kind,
                message.decision.action.model_dump(),
            )
        )

    @message_handler
    async def advance(self, message: AdvanceGame, ctx: MessageContext) -> None:
        """接收外层比赛时钟的步进消息，发起下一步或结算本轮动作。"""
        if ctx.sender is not None:
            raise PermissionError("只有本局运行器可以推进主持人")
        game = self.game
        phase, day, alive = game["phase"], game["day"], list(game["alive"])
        ballot = (2 if game["revote"] else 1) if phase in ("vote", "tally") else None
        kind_is_move = phase in ("night", "seer", "witch", "hunter", "speech", "vote")
        turn = Turn(
            day=day,
            phase=phase,
            ballot_round=ballot,
            action_id=f"A{len(game['actions']) + 1:04d}" if kind_is_move else None,
        )
        offset = len(game["events"])
        if not game["deliveries"]:
            await self._deliver_events(
                0,
                Turn(day=day, phase="setup", ballot_round=None, action_id=None),
                alive,
            )
        if phase == "dawn":
            Moderator.announce_dawn(game)
        elif phase == "tally":
            Moderator.resolve_votes(game)
        else:
            seat, targets = Moderator.next_player(game, phase)
            self.request = RequestAction(
                turn=turn, alive=alive, legal_targets=list(targets)
            )
            self.submission = None
            try:
                await self.send_message(self.request, player_id(seat, self.id.key))
                submitted = self.submission
                if submitted is None:
                    raise RuntimeError("玩家未向主持人提交提案")
                Moderator.accept_action(
                    game, submitted.view, phase, targets, submitted.decision
                )
            except Exception as error:
                if receipt := getattr(error, "request_receipt", None):
                    self._append_receipt(receipt)
                prior = self.submission
                view = prior.view if prior else getattr(error, "player_view", None)
                trace = prior.decision.trace if prior else getattr(error, "trace", None)
                game["failed_attempts"].append(
                    {
                        "id": f"F{len(game['failed_attempts']) + 1:04d}",
                        "seat": seat,
                        "day": day,
                        "phase": phase,
                        "kind": phase,
                        "legal_targets": list(targets),
                        "view": view.model_dump() if view else None,
                        "trace": trace,
                        "error_type": type(error).__name__,
                        "calls": getattr(error, "calls", [])
                        or (trace or {}).get("calls", []),
                    }
                )
                raise
            finally:
                self.request = None
                self.submission = None
        await self._deliver_events(offset, turn, alive)


def seat_factory(game: dict, seat: int, policy: DecisionMaker):
    """为每个 AutoGen 工厂复制一张身份卡及该收件人此前实际收到的观察。"""
    own = next(p for p in game["players"] if p["seat"] == seat)
    others = [
        p["seat"]
        for p in game["players"]
        if own["role"] == "wolf" and p["role"] == "wolf" and p["seat"] != seat
    ]
    card = RoleCard(seat, own["role"], own["personality"], others)
    inbox = [
        GameEvent.model_validate(deepcopy(r["payload"]))
        for r in game["deliveries"]
        if r["message_type"] == "observation" and r["recipient"] == f"player:{seat}"
    ]
    return lambda: SeatAgent(card, policy, inbox)
