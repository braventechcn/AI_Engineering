"""研究、撰写、证据审核与编辑角色，各角色只接收本阶段所需的产物。"""

import re

from .mcp_client import ResearchMCPClient
from .model_client import StructuredChatClient
from .schemas import Claim, Draft, EditedArticle, ResearchPlan, Review


class ResearcherAgent:
    """决定搜索主题，通过 MCP 获取可引用原文。"""

    def __init__(
        self,
        model_client: StructuredChatClient | None,
        research_client: ResearchMCPClient,
    ) -> None:
        """绑定规划模型和 MCP 读取客户端。"""
        self.model_client = model_client
        self.research_client = research_client

    async def collect_sources(
        self, topic: str, feedback: str
    ) -> tuple[list[dict], list[str], int]:
        """规划检索词，收集已读取的证据并保留工具尝试次数。"""
        if self.model_client:
            plan = await self.model_client.generate(
                "你是研究员。围绕主题和审核要求生成1至3个简短中文检索词组，保持关键词具体。",
                {"topic": topic, "feedback": feedback},
                ResearchPlan,
            )
        else:
            plan = ResearchPlan(queries=[topic])
            if feedback and feedback != topic:
                plan.queries.append(feedback)
        sources, attempts = await self.research_client.fetch_sources(plan.queries)
        return sources, plan.queries, attempts


class WriterAgent:
    """根据已读取的材料生成带出处的段落，返工时接收上一稿和审核意见。"""

    def __init__(self, model_client: StructuredChatClient | None) -> None:
        """可选模型客户端提供远程生成，默认使用本地策略。"""
        self.model_client = model_client

    async def write_draft(
        self, topic: str, sources: list[dict], feedback: str, previous_draft: dict
    ) -> Draft:
        """从证据生成初稿，或根据上一轮意见完成改写。"""
        if self.model_client:
            return await self.model_client.generate(
                "你是撰稿人。围绕用户主题编写简短中文文章，每段标注能支撑该段的来源 ID。"
                "根据反馈修订草稿，保留必要差别，不引入资料以外的数字、案例或结论。",
                dict(
                    topic=topic,
                    sources=sources,
                    feedback=feedback,
                    previous=previous_draft,
                ),
                Draft,
            )
        claims = []
        for source in sources[:4]:
            # 离线模式采用抽取式写作，事实来自已读取的教学资料。
            facts = source["text"].splitlines()
            claims.append(Claim(text="".join(facts[:2]), citations=[source["id"]]))
        title = (
            re.sub(r"^请?(帮我)?写一篇(关于)?", "", topic).split("，")[0].strip("。？ ")
        )
        return Draft(title=title or topic, claims=claims)


def _check_citations(document: Draft | EditedArticle, sources: list[dict]) -> str:
    """验证引用编号、正文和来源映射，返回可送给撰稿人的具体意见。"""
    known = {source["id"] for source in sources}
    for index, claim in enumerate(document.claims, 1):
        unknown = set(claim.citations) - known
        if unknown:
            return f"第 {index} 段引用了未读取的来源 {', '.join(sorted(unknown))}"
        if not claim.text.strip():
            return f"第 {index} 段缺少正文"
    return ""


def _normalize_text(text: str) -> str:
    """离线摘录核对时忽略标点和空白。"""
    return "".join(re.findall(r"\w+", text)).casefold()


class ReviewerAgent:
    """先检查引用，再判定事实与任务要求是否得到证据支持。"""

    def __init__(self, model_client: StructuredChatClient | None) -> None:
        """可选模型客户端提供远程生成，默认使用本地策略。"""
        self.model_client = model_client

    async def review_article(
        self, topic: str, draft: Draft | EditedArticle, sources: list[dict]
    ) -> Review:
        """检查引用完整性、事实依据与任务要求，给出下一阶段决策。"""
        if issue := _check_citations(draft, sources):
            return Review(decision="rewrite", feedback=issue)
        if self.model_client:
            return await self.model_client.generate(
                "你是事实审核员。逐段将结论与所引原文比对，并检查是否回应主题。"
                "资料不足返回 research 并提出检索关键词，材料足够而写错返回 rewrite 并定位段落，全部通过才 approve。",
                {"topic": topic, "draft": draft.model_dump(), "sources": sources},
                Review,
            )
        texts = {row["id"]: _normalize_text(row["text"]) for row in sources}
        for index, claim in enumerate(draft.claims, 1):
            evidence = " ".join(texts[key] for key in claim.citations)
            for sentence in re.split("[。！？；\n]", claim.text):
                normalized_sentence = _normalize_text(sentence)
                if normalized_sentence and normalized_sentence not in evidence:
                    return Review(
                        decision="rewrite",
                        feedback=f"第 {index} 段的句子缺乏原文依据：{sentence[:60]}",
                    )
        return Review(decision="approve", feedback="各段摘录与所引来源一致。")


class EditorAgent:
    """润色通过审核的稿件，交回审核员验证最终措辞。"""

    def __init__(self, model_client: StructuredChatClient | None) -> None:
        """可选模型客户端提供远程生成，默认使用本地策略。"""
        self.model_client = model_client

    async def edit_draft(
        self, topic: str, draft: Draft, sources: list[dict]
    ) -> EditedArticle:
        """依据已审核的草稿编辑终稿，保留段落的证据标识。"""
        if self.model_client:
            return await self.model_client.generate(
                "你是中文编辑。整理文章结构与行文，提高可读性；保留已审核的事实和来源 ID，"
                "不得新增事实、改动数字或删除重要证据。",
                {
                    "topic": topic,
                    "approved_draft": draft.model_dump(),
                    "sources": sources,
                },
                EditedArticle,
            )
        claims = [
            Claim(
                text=re.sub(r"[ \t]+", " ", claim.text.strip()).replace("；", "。"),
                citations=claim.citations,
            )
            for claim in draft.claims
        ]
        return EditedArticle(
            title=draft.title.removesuffix("的中文文章").removesuffix("的文章"),
            claims=claims,
        )


def render_article(document: EditedArticle, sources: list[dict]) -> str:
    """按正文首次引用排序并生成稳定的脚注与来源列表。"""
    cited = list(dict.fromkeys(key for c in document.claims for key in c.citations))
    index = {key: i for i, key in enumerate(cited, 1)}
    records = {source["id"]: source for source in sources}
    parts = ["# " + document.title]
    for claim in document.claims:
        parts.append(
            claim.text
            + " "
            + "".join(f"[{index[key]}]" for key in dict.fromkeys(claim.citations))
        )
    refs = [
        f"[{index[key]}] {records[key]['title']} · {records[key]['origin']} · {records[key]['uri']}"
        for key in cited
    ]
    parts.extend(["## 来源", "\n\n".join(refs)])
    return "\n\n".join(parts)
