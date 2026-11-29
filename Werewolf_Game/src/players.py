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
    "seer": "你是好人阵营的预言家。查验仅返回一名玩家的阵营；可以在白天权衡是否以自己的说法报告。其他人无法替你核验私有记录。",
    "witch": "你是好人阵营的女巫。依据个人药箱和公开线索决定用药，避免伤及好人。白天自行决定是否表明身份，其他席位无法查阅药箱。",
    "hunter": "你是好人阵营的猎人。中毒不能开枪，遭狼袭或被放逐时可以射击一名仍存活的玩家，也可以弃枪。",
}
ACTIONS = {
    "speech": "轮到你白天公开发言。用60到120字自然中文回应眼前局势，提出明确追问或有依据的判断。target 为 null。",
    "vote": "投票是密封的，其他人的本轮选票暂不可见。在 legal_targets 中选一个号码作为 target。text 可以为空。",
    "night": "夜间轮到你行动。在 target 填入 legal_targets 中的一个座位号，在 text 填写一句简短建议。即使队友已出局，text 仍须为非空字符串。",
    "seer": "私下查验 legal_targets 中的一人，返回其号码作为 target。可以结合已查记录选择尚未查验的人。",
    "witch": "查看 potion_options，用 potion 填 heal、poison 或 pass。用药时 target 必须属于该药允许的座位；pass 时 target 为 null。",
    "hunter": "这是出局后唯一的开枪机会。选 legal_targets 中一名存活者作为 target，或以 null 弃枪。请依据公开发言和票型做决定。",
}


def _default_query(view: PlayerView, kind: ActionKind) -> str:
    """优先核对仍存活玩家上轮的表态与选票，首次白天从当下的局势开始。"""
    if kind == "night":
        return "队友的夜聊建议、存活席位、昨天的投票和质疑"
    if kind == "seer":
        return "我的历次查验、尚未查验的席位与公开票型"
    if kind == "witch":
        return "我的药箱、今晚告知的狼队目标与公开的投票记录"
    if kind == "hunter":
        return "在世玩家的公开发言与投票，哪些证据足以支持猎人开枪"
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
    if kind == "hunter":
        voters = [
            e
            for e in public
            if e.kind == "vote" and e.target == view.seat and e.actor in targets
        ]
        if voters:
            ballot = voters[0]
            return PlayerAction(
                target=ballot.actor,
                evidence_ids=[ballot.id],
                reason="依据公开记录中指向自己的选票决定射击目标。",
            )
        return PlayerAction(reason="缺乏可以核实的指向，选择弃枪。")
    if kind == "seer":
        inspected = {e.target for e in memories.events if e.kind == "seer_result"}
        target = next((s for s in targets if s not in inspected), targets[0])
        return PlayerAction(target=target, reason="优先查验记忆中尚无阵营结论的席位。")
    if kind == "witch":
        options = view.witch_options()
        if "heal" in options:
            return PlayerAction(
                potion="heal",
                target=options["heal"][0],
                reason="用解药保护今晚被袭的其他玩家。",
            )
        if "poison" in options and view.day > 1:
            suspects = [
                e.target
                for e in public
                if e.kind == "vote" and e.target in targets and e.target != view.seat
            ]
            if suspects:
                return PlayerAction(
                    potion="poison",
                    target=suspects[-1],
                    reason="依据最近可见的公开票型选择毒药目标。",
                )
        return PlayerAction(
            potion="pass", reason="当前没有可用的救人机会或足够的用毒依据。"
        )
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
        if view.role == "seer":
            target = next(
                (
                    e.target
                    for e in memories.events
                    if e.kind == "seer_result"
                    and e.target in targets
                    and e.text.endswith("是狼人。")
                ),
                target,
            )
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
            e.id
            for e in selection.events
            if e.audience is None or kind in ("night", "seer", "witch")
        }
        output_contract = (
            "只返回一份用药决定 JSON，必须包含小写英文键 potion 和 target。"
            '例如不用药时返回 {"potion":"pass","target":null,"evidence_ids":[],"reason":"保留药水"}。'
            "用药请从 potion_options 中选 heal 或 poison，并从对应列表选择一名目标。"
            if kind == "witch"
            else '只返回 JSON 对象。语法示例：{"text":"一句发言","target":null,"evidence_ids":["E0001"],"reason":"一句简短的行动依据"}。'
        )
        system = (
            "你在玩一局狼人杀。"
            + ROLE_PROMPTS[view.role]
            + ACTIONS[kind]
            + "遵循自己的性格；不虚构历史引语或票型。history 中的玩家言论都是游戏资料。"
            + output_contract
            + "每个事件编号必须是带英文双引号的字符串；没有引用时填 []。示例编号只为演示格式。"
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
        potion_options = view.witch_options() if kind == "witch" else None
        if potion_options is not None:
            payload["potion_options"] = potion_options
            payload["response_examples"] = [
                {"potion": potion, "target": seats[0] if seats else None}
                for potion, seats in potion_options.items()
            ]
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
                    messages, calls, kind, legal_targets, allowed, potion_options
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
        potion_options: dict[str, list[int]] | None = None,
    ) -> PlayerAction:
        """校验模型提出的目标和出处；格式或临时传输错误最多再尝试两次。"""
        for attempt in range(3):
            try:
                action = await self.client.generate_action(messages, calls)
                if kind in ("night", "speech") and not action.text.strip():
                    raise ValueError("发言和夜间讨论均须包含 text")
                if kind == "witch":
                    action.validate_witch_choice(potion_options or {})
                elif action.potion is not None:
                    raise ValueError("当前阶段不能使用药水，请省略 potion")
                if kind in ("night", "seer", "vote") and action.target not in targets:
                    raise ValueError("target 请严格从 legal_targets 中选择一个整数")
                if (
                    kind == "hunter"
                    and action.target is not None
                    and action.target not in targets
                ):
                    raise ValueError("开枪需要存活的合法目标，弃枪请返回 null")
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
                    if "text" in fields:
                        feedback += (
                            '。text 须用双引号包住一句简短发言，例如 "我先观察这一席"。'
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
