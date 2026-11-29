"""按座位权限检索局内情景记忆。事实以事件 ID 为准，个人笔记属于观点。"""

import math
import re
from collections import Counter
from dataclasses import dataclass

from .schemas import GameEvent, PlayerView

# 将常见的同义表述投影到对局概念上。词表很小，便于离线复现与解释。
CONCEPTS = {
    "trust": ("信任", "可信", "放心", "保人", "偏好", "好人", "支持", "站边", "相信"),
    "suspect": (
        "怀疑",
        "可疑",
        "疑点",
        "关注",
        "警惕",
        "像狼",
        "质疑",
        "不信",
        "可追问",
    ),
    "vote": ("票", "票型", "投给", "投了", "投谁", "放逐", "出票", "公投"),
    "statement": (
        "发言",
        "原话",
        "说过",
        "说法",
        "立场",
        "表态",
        "承诺",
        "解释",
        "态度",
    ),
    "change": ("转变", "改变", "改口", "改票", "动摇", "矛盾", "一致", "对照", "变化"),
    "night": ("夜间", "夜晚", "入夜", "夜聊", "夜谈", "刀口", "天亮"),
}
LABELS = {
    "speech": "发言",
    "vote": "投票",
    "wolf_chat": "狼队夜聊",
    "seer_result": "私下验人",
    "witch_status": "私人药箱",
    "witch_action": "私人用药",
    "hunter_shot": "猎人开枪",
    "note": "个人判断",
    "dawn": "天亮",
    "vote_tie": "平票",
    "exile": "出局",
    "game_opened": "开局",
    "game_over": "终局",
}


def mentioned_seats(text: str) -> list[int]:
    """按出现顺序提取发言里明确点名的座位。"""
    matches = re.finditer(r"(?:[PpＰｐ]\s*|玩家\s*)([1-9]\d*)|([1-9]\d*)\s*号", text)
    return list(dict.fromkeys(int(m[1] or m[2]) for m in matches))


def _terms(text: str) -> set[str]:
    """提取中文字符与二元组，保留拉丁单词和数字。"""
    words = set(re.findall(r"[a-z0-9]+", text.casefold()))
    for piece in re.findall(r"[\u3400-\u9fff]+", text):
        words.update(piece)
        words.update(piece[i : i + 2] for i in range(len(piece) - 1))
    return words


def _concept_vector(text: str) -> list[float]:
    """以固定的游戏概念及其同义词，生成可解释的小型语义向量。"""
    return [
        float(sum(word in text for word in variants)) for variants in CONCEPTS.values()
    ]


def _cosine(left: list[float], right: list[float]) -> float:
    """计算两个概念向量的余弦相似度，空向量相似度为零。"""
    norm = math.sqrt(sum(x * x for x in left) * sum(y * y for y in right))
    return sum(x * y for x, y in zip(left, right, strict=True)) / norm if norm else 0.0


def render_event(event: GameEvent) -> str:
    """为最近历史和检索历史生成完全相同的证据行。"""
    actor = f" {event.actor}号" if event.actor is not None else ""
    target = f" → {event.target}号" if event.target is not None else ""
    return f"[{event.id}] 第{event.day}天 {LABELS.get(event.kind, event.kind)}{actor}{target}｜{event.text}"


@dataclass
class MemorySelection:
    """记录真正进入提示词的原文及通过相关性召回的事件编号。"""

    events: list[GameEvent]
    retrieved_event_ids: list[str]

    @property
    def text(self) -> str:
        """返回按真实时间排列并可逐条追溯的记忆片段。"""
        return "\n".join(render_event(event) for event in self.events)


class EventMemory:
    """先限制座位与时间，再融合席位、行动、词项及语义相似度。"""

    @staticmethod
    def select(
        view: PlayerView, query: str, *, rag_enabled: bool, budget: int
    ) -> MemorySelection:
        """使用相同的字符上限比较最近历史与包含相关历史的上下文。"""
        if budget < 1:
            raise ValueError("记忆字符预算必须为正数")
        # 同日动作顺序由主持人构造决策前缀。这里再检查日期和受众，避免误用外部拼接的视角。
        visible = [
            e
            for e in view.events
            if e.day <= view.day and (e.audience is None or view.seat in e.audience)
        ]
        selected: dict[str, GameEvent] = {}
        retrieved: list[str] = []
        used = 0

        def include(event: GameEvent, limit: int) -> bool:
            """按完整事件装入，超出单次总预算的长记录显示可容纳的前缀。"""
            nonlocal used
            if event.id in selected:
                return False
            content = render_event(event)
            if len(content) > budget:
                header_size = len(content) - len(event.text)
                if header_size >= budget:
                    return False
                event = event.model_copy(
                    update={"text": event.text[: budget - header_size - 1] + "…"}
                )
                content = render_event(event)
            size = len(content) + bool(selected)
            if used + size > limit:
                return False
            used += size
            selected[event.id] = event
            return True

        if rag_enabled and query and visible:
            focus = mentioned_seats(query)
            old_day = (
                view.day - 1 if re.search(r"昨天|前一天|上(?:一)?轮", query) else None
            )
            numbered_day = re.search(r"(?:第\s*|[Dd]\s*)(\d+)\s*(?:天|日)?", query)
            if numbered_day:
                old_day = int(numbered_day[1])
            elif "第一天" in query or "首日" in query:
                old_day = 1
            query_terms = _terms(query)
            query_concepts = _concept_vector(query)
            candidates = [
                e
                for e in visible
                if e.kind
                in {
                    "speech",
                    "vote",
                    "note",
                    "wolf_chat",
                    "exile",
                    "dawn",
                    "seer_result",
                    "witch_status",
                    "witch_action",
                    "hunter_shot",
                }
            ]
            features = {e.id: _terms(render_event(e)) for e in candidates}
            frequency = Counter(term for tokens in features.values() for term in tokens)

            def score(e: GameEvent) -> float:
                """词项按局内逆文档频率加权，精确席位和时间命中拥有更高权重。"""
                shared_terms = features[e.id] & query_terms
                lexical = sum(
                    math.log1p(len(candidates) / (1 + frequency[t]))
                    for t in shared_terms
                )
                lexical /= math.sqrt(max(1, len(features[e.id])))
                semantic = _cosine(query_concepts, _concept_vector(render_event(e)))
                owner = 8.0 if focus and e.actor == focus[0] else 0.0
                mentioned = set(mentioned_seats(e.text))
                if e.target:
                    mentioned.add(e.target)
                related = 1.8 * len(set(focus[1:]) & mentioned)
                day_match = 3.0 if e.day == old_day else 0.0
                return lexical + 2.5 * semantic + owner + related + day_match

            # 神职当夜行动首先需要已获准读取的查验、库存与用药事实。
            skill_history = {
                "seer": {"seer_result"},
                "witch": {"witch_status", "witch_action"},
            }.get(view.phase, set())
            ranked = sorted(
                reversed(candidates),
                key=lambda e: (e.kind in skill_history, score(e)),
                reverse=True,
            )
            # 同时询问立场与票型时，为两类事实各保留一个匹配的事件。
            preferred = []
            if (
                focus
                and any(w in query for w in CONCEPTS["vote"])
                and any(w in query for w in CONCEPTS["statement"])
            ):
                for kind in ("speech", "vote"):
                    match = next(
                        (
                            e
                            for e in ranked
                            if e.kind == kind
                            and e.actor == focus[0]
                            and (old_day is None or e.day == old_day)
                        ),
                        None,
                    )
                    if match is not None:
                        preferred.append(match)
            for event in preferred:
                if include(event, budget):
                    retrieved.append(event.id)
            for event in ranked:
                if include(event, int(budget * 0.78)):
                    retrieved.append(event.id)
        for event in reversed(visible):
            include(event, budget)
        return MemorySelection(
            [selected[e.id] for e in visible if e.id in selected], retrieved
        )
