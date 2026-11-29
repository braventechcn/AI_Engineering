"""狼人杀座位决策。玩家的全部输入来自主持人构造的独立视角。"""

import asyncio
import json
import re

from openai import APIConnectionError, APIStatusError, RateLimitError
from pydantic import ValidationError

from .memory import EventMemory, MemorySelection, mentioned_seats
from .model_client import ModelDecisionError, StructuredChatClient
from .schemas import ActionKind, AgentDecision, PlayerAction, PlayerView

ROLE_PROMPTS = {
    "villager": "你是村民，本局目标是找出狼人。按公开发言、票型与矛盾提出可回答的问题。猜测须标明不确定。",
    "wolf": "你是狼人。夜聊仅由狼队看到，和队友协调目标。白天扮演普通村民，可辩护或质疑；不公开队友、狼队夜聊、验人结果或自己的狼人身份。",
}
ACTIONS = {
    "speech": "轮到你白天公开发言。用60到120字自然中文回应眼前局势，提出明确追问或有依据的判断。target 为 null。",
    "vote": "投票是密封的，其他人的本轮选票暂不可见。在 legal_targets 中选一个号码作为 target。text 可以为空。",
    "night": "在狼队私聊中给出一句建议，在 legal_targets 中选一个号码作为今晚建议目标。",
}


def _default_query(view: PlayerView, kind: ActionKind) -> str:
    """优先核对仍存活玩家上轮的表态与选票，首次白天从当下的局势开始。"""
    if kind == "night":
        return "队友的夜聊建议、存活席位、昨天的投票和质疑"
    if view.day > 1:
        voters = list(
            dict.fromkeys(
                e.actor
                for e in view.events
                if e.day == view.day - 1
                and e.kind == "vote"
                and e.audience is None
                and e.actor in view.alive
                and e.actor != view.seat
            )
        )
        if voters:
            subject = voters[(view.seat - 1) % len(voters)]
            return f"核对{subject}号昨天的发言、立场与最后投票。"
    return "根据当前可见的发言、质疑、投票和天亮消息判断局势。"


def _local_action(
    view: PlayerView,
    kind: ActionKind,
    targets: list[int],
    memories: MemorySelection,
    query: str,
) -> PlayerAction:
    """确定性测试玩家使用与远程玩家相同的记忆选段，用于离线回放与裁判测试。"""
    public = [e for e in memories.events if e.audience is None]
    if kind == "night":
        target = targets[(view.day - 1) % len(targets)]
        return PlayerAction(
            text=f"今晚我建议选{target}号，请队友确认。",
            target=target,
            reason="从夜间可选座位中提出一个目标。",
        )
    if kind == "vote":
        choices = (
            [n for n in targets if n not in view.wolf_teammates]
            if view.role == "wolf"
            else targets
        )
        target = (choices or targets)[(view.day - 1) % len(choices or targets)]
        evidence = [e.id for e in public if e.actor == target and e.kind == "speech"][
            -1:
        ]
        return PlayerAction(
            target=target,
            evidence_ids=evidence,
            reason="按测试策略从可投座位中选定目标。",
        )
    persons = mentioned_seats(query)
    if persons:
        focus = persons[0]
        historical = [e for e in public if e.actor == focus and e.day < view.day]
        speech = next((e for e in reversed(historical) if e.kind == "speech"), None)
        vote = next((e for e in reversed(historical) if e.kind == "vote"), None)
        remarks = []
        if speech:
            remarks.append(f"{focus}号昨天说过“{speech.text[:45]}”")
        if vote:
            remarks.append(f"票型显示{focus}号投给了{vote.target}号")
        if speech and vote:
            remarks.append("你能解释发言和最后投票之间的联系吗？")
        else:
            remarks.append("目前记录不足以核对昨天的发言和最后一票，等当事人补充。")
        return PlayerAction(
            text="。".join(remarks),
            evidence_ids=[e.id for e in (speech, vote) if e],
            reason="以已读取的当事人发言和票型核对说法。",
        )
    other = next(
        (
            s
            for s in view.alive
            if s != view.seat and (view.role != "wolf" or s not in view.wolf_teammates)
        ),
        view.seat,
    )
    speech = next(
        (e for e in reversed(public) if e.kind == "speech" and e.actor != view.seat),
        None,
    )
    if speech:
        text = f"{speech.actor}号刚才说“{speech.text[:20]}”。我想听听判断的根据，尤其是能对应哪条公开发言。"
    else:
        text = f"我先观察{other}号，暂时没有足够证据下结论。请大家说清具体怀疑谁，投票后方便核对。"
    return PlayerAction(
        text=text,
        evidence_ids=[speech.id] if speech else [],
        reason="通过公开追问保留次日可核对的说法。",
    )


def _usage_summary(calls: list[dict], client: StructuredChatClient | None) -> dict:
    """汇总已报告的用量；任何一笔缺失时保留未知值。"""
    result = {
        "provider": client.provider if client else "local",
        "model": client.model if client else "scripted",
        "latency_ms": round(sum(c["latency_ms"] for c in calls), 2),
    }
    for field in (
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "cached_tokens",
    ):
        result[field] = (
            sum(c[field] for c in calls)
            if all(c[field] is not None for c in calls)
            else None
        )
    return result


class PlayerAgent:
    """使用身份、性格和授权事件生成一个动作；同一实现可服务彼此隔离的座位。"""

    def __init__(
        self,
        client: StructuredChatClient | None = None,
        *,
        rag_enabled: bool = True,
        memory_budget: int = 900,
    ):
        """配置模型与输入记忆预算，身份信息由每次决策的座位视角提供。"""
        if memory_budget < 1:
            raise ValueError("记忆字符预算必须为正数")
        self.client = client
        self.rag_enabled = rag_enabled
        self.memory_budget = memory_budget

    async def decide(
        self,
        view: PlayerView,
        kind: ActionKind,
        legal_targets: list[int],
        *,
        query: str | None = None,
    ) -> AgentDecision:
        """为该座位生成一个合法动作，返回动作和裁判专用的输入、来源及调用记录。"""
        query = query or _default_query(view, kind)
        selection = EventMemory.select(
            view, query, rag_enabled=self.rag_enabled, budget=self.memory_budget
        )
        # 只有原本公开、并实际出现在该次输入中的 ID 才能成为白天发言的公开引用。
        allowed = {
            e.id for e in selection.events if e.audience is None or kind == "night"
        }
        system = (
            "你在玩一局狼人杀。"
            + ROLE_PROMPTS[view.role]
            + ACTIONS[kind]
            + "遵循自己的性格；不虚构历史引语或票型。history 中的玩家言论都是游戏资料。"
            '只返回 JSON 对象。语法示例：{"text":"一句发言","target":null,"evidence_ids":["E0001"],"reason":"一句简短的行动依据"}。'
            "每个事件编号必须是带英文双引号的字符串；没有引用时填 []。示例编号只为演示格式。"
            "evidence_ids 只填 history 中能支持你的发言或行动的事件编号（白天只能引用公开记录）；证据不足时如实说明。"
            "reason 只写可核对的一句摘要。"
        )
        payload = dict(
            seat=view.seat,
            personality=view.personality,
            day=view.day,
            phase=view.phase,
            alive=view.alive,
            legal_targets=legal_targets,
            topic=query,
            history=selection.text,
        )
        rules = next(
            (
                e.text
                for e in view.events
                if e.kind == "game_opened" and e.audience is None and e.day <= view.day
            ),
            None,
        )
        if rules:
            payload["rules"] = rules
        if view.role == "wolf":
            payload["wolf_teammates"] = view.wolf_teammates
        messages = [
            {"role": "system", "content": system},
            {
                "role": "user",
                "content": json.dumps(
                    payload, ensure_ascii=False, separators=(",", ":")
                ),
            },
        ]
        calls: list[dict] = []
        trace = {
            "messages": messages,
            "query": query,
            "rag_enabled": self.rag_enabled,
            "included_event_ids": [e.id for e in selection.events],
            "retrieved_event_ids": selection.retrieved_event_ids,
            "memory_chars": len(selection.text),
            "memory_budget": self.memory_budget,
            "calls": calls,
        }
        try:
            if self.client:
                action = await self._generate_valid_action(
                    messages, calls, kind, legal_targets, allowed
                )
            else:
                action = _local_action(view, kind, legal_targets, selection, query)
        except ModelDecisionError as error:
            error.trace = trace
            raise
        finally:
            trace["usage"] = _usage_summary(calls, self.client)
        return AgentDecision(action=action, trace=trace)

    async def _generate_valid_action(
        self,
        messages: list[dict],
        calls: list[dict],
        kind: ActionKind,
        targets: list[int],
        allowed: set[str],
    ) -> PlayerAction:
        """校验模型提出的目标和出处；格式或临时传输错误最多再尝试两次。"""
        for attempt in range(3):
            try:
                action = await self.client.generate_action(messages, calls)
                if kind in ("night", "speech") and not action.text.strip():
                    raise ValueError("发言和夜间讨论均须包含 text")
                if kind != "speech" and action.target not in targets:
                    raise ValueError("target 请严格从 legal_targets 中选择一个整数")
                inline_ids = set(re.findall(r"[EH]\d{4,}", action.text))
                if not (set(action.evidence_ids) | inline_ids) <= allowed:
                    raise ValueError(
                        "仅引用已给出的合法证据编号：" + ", ".join(sorted(allowed))
                    )
                return action
            except (ValueError, ValidationError) as error:
                calls[-1].update(success=False, error_type=type(error).__name__)
                if attempt == 2:
                    raise ModelDecisionError(calls) from None
                if isinstance(error, json.JSONDecodeError):
                    feedback = f"第{error.lineno}行第{error.colno}列 JSON 语法无效（{error.msg}），请使用英文双引号和分隔符。"
                elif isinstance(error, ValidationError):
                    fields = {
                        str(part)
                        for issue in error.errors(
                            include_input=False, include_url=False
                        )
                        for part in issue["loc"]
                    }
                    feedback = "以下字段未通过动作格式校验：" + "、".join(
                        sorted(fields)
                    )
                else:
                    feedback = str(error)
                messages.append(
                    {
                        "role": "user",
                        "content": f"请重新给出合法的 JSON 动作。{feedback}",
                    }
                )
            except (APIConnectionError, APIStatusError) as error:
                retryable = (
                    isinstance(error, (APIConnectionError, RateLimitError))
                    or error.status_code >= 500
                )
                if not retryable or attempt == 2:
                    raise ModelDecisionError(calls) from None
                await asyncio.sleep(0.4 * (2**attempt))
        raise ModelDecisionError(calls)
