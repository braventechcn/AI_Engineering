"""游戏主持人的确定性规则、可见事件及玩家视角。"""

import random
from collections import Counter

from .schemas import ActionKind, AgentDecision, GameEvent, PlayerView

PERSONALITIES = (
    "善于追问原话，措辞谨慎",
    "直率，愿意公开修正自己的判断",
    "冷静，习惯比较发言和票型",
    "善于倾听，喜欢邀请沉默者回应",
    "简明果断，先表态再给理由",
    "温和，常要求别人澄清措辞",
    "擅长归纳，关注观点如何变化",
    "敢于质疑，愿意为少数意见辩护",
)


class Moderator:
    """执行局内公共规则，决定每个座位能看到的事件。"""

    @staticmethod
    def create_game(mode: str, seed: int, game_id: str) -> dict:
        """分别随机分配身份与性格，记录开局规则。"""
        if mode not in ("teaching", "standard"):
            raise ValueError("mode 须为 teaching（五人）或 standard（八人）")
        count = 5 if mode == "teaching" else 8
        rng = random.Random(seed)
        wolves = set(rng.sample(range(1, count + 1), 2))
        personalities = rng.sample(PERSONALITIES, count)
        players = [
            {
                "seat": seat,
                "personality": personalities[seat - 1],
                "role": "wolf" if seat in wolves else "villager",
            }
            for seat in range(1, count + 1)
        ]
        game = {
            "schema_version": 1,
            "game_id": game_id,
            "mode": mode,
            "seed": seed,
            "players": players,
            "alive": list(range(1, count + 1)),
            "day": 1,
            "phase": "night",
            "winner": None,
            "pending": {},
            "revote": False,
            "candidates": [],
            "events": [],
            "actions": [],
            "failed_attempts": [],
        }
        night_rule = (
            "首夜只相认与讨论，无人出局。" if mode == "teaching" else "首夜正常行动。"
        )
        Moderator.record_event(
            game,
            "game_opened",
            f"{count} 人局开始，2 名狼人。{night_rule}"
            "白天依次发言、密封投票。平票复投一次，再平票无人出局。"
            "每次出局后，狼人全部出局则村民获胜，狼人达到存活村民人数则狼人获胜。",
        )
        return game

    @staticmethod
    def record_event(game: dict, kind: str, text: str, **fields) -> None:
        """公开、私有事件分别编号，公开序号的间隔不会透露夜间私聊的次数。"""
        public = fields.get("audience") is None
        prefix = "E" if public else "H"
        count = sum((e["audience"] is None) == public for e in game["events"])
        event = GameEvent(
            id=f"{prefix}{count + 1:04d}",
            day=game["day"],
            phase=game["phase"],
            kind=kind,
            text=text,
            **fields,
        )
        game["events"].append(event.model_dump())

    @staticmethod
    def living_wolves(game: dict) -> list[int]:
        """从裁判身份表中选出当前能参与狼队行动的座位。"""
        return [
            p["seat"]
            for p in game["players"]
            if p["role"] == "wolf" and p["seat"] in game["alive"]
        ]

    @staticmethod
    def player_view(game: dict, seat: int) -> PlayerView:
        """在召回或调用模型前，仅投影已发生且此座位有权看到的事件。"""
        player = next(p for p in game["players"] if p["seat"] == seat)
        teammates = [
            p["seat"]
            for p in game["players"]
            if player["role"] == "wolf" and p["role"] == "wolf" and p["seat"] != seat
        ]
        return PlayerView(
            game_id=game["game_id"],
            seat=seat,
            role=player["role"],
            personality=player["personality"],
            wolf_teammates=teammates,
            alive=list(game["alive"]),
            day=game["day"],
            phase=game["phase"],
            events=[
                GameEvent.model_validate(e)
                for e in game["events"]
                if e["audience"] is None or seat in e["audience"]
            ],
        )

    @staticmethod
    def next_player(game: dict, kind: ActionKind) -> tuple[int, list[int]]:
        """选下一个未提交的玩家，按当前轮次限制可选目标。"""
        actors = Moderator.living_wolves(game) if kind == "night" else game["alive"]
        seat = next(actor for actor in actors if str(actor) not in game["pending"])
        if kind == "night":
            targets = [p for p in game["alive"] if p not in actors]
        elif kind == "vote":
            candidates = game["candidates"] if game["revote"] else game["alive"]
            targets = [p for p in candidates if p != seat]
        else:
            targets = []
        return seat, targets

    @staticmethod
    def accept_action(
        game: dict,
        view: PlayerView,
        kind: ActionKind,
        legal_targets: list[int],
        decision: AgentDecision,
    ) -> None:
        """校验并登记一名玩家的行动；全员投票完成前不公开任何票型。"""
        action = decision.action.model_copy(deep=True)
        if kind in ("night", "vote") and action.target not in legal_targets:
            raise ValueError(f"{view.seat} 号提交了非法目标")
        if kind in ("speech", "night") and not action.text.strip():
            raise ValueError("发言或夜间讨论不能为空")
        if kind == "speech":
            action.target = None
        citable = {e.id for e in view.events if kind == "night" or e.audience is None}
        rejected = [k for k in action.evidence_ids if k not in citable]
        action.evidence_ids = list(
            dict.fromkeys(k for k in action.evidence_ids if k in citable)
        )
        game["actions"].append(
            {
                "id": f"A{len(game['actions']) + 1:04d}",
                "day": view.day,
                "phase": view.phase,
                "kind": kind,
                "seat": view.seat,
                "legal_targets": legal_targets,
                "view": view.model_dump(),
                "action": action.model_dump(),
                "trace": decision.trace,
                "rejected_evidence_ids": rejected,
            }
        )
        game["pending"][str(view.seat)] = action.target
        if kind == "night":
            Moderator.record_event(
                game,
                "wolf_chat",
                action.text,
                actor=view.seat,
                target=action.target,
                audience=Moderator.living_wolves(game),
                evidence_ids=action.evidence_ids,
            )
        elif kind == "speech":
            Moderator.record_event(
                game,
                "speech",
                action.text,
                actor=view.seat,
                evidence_ids=action.evidence_ids,
            )
        if action.reason.strip():
            Moderator.record_event(
                game, "note", action.reason, actor=view.seat, audience=[view.seat]
            )
        actors = Moderator.living_wolves(game) if kind == "night" else game["alive"]
        if len(game["pending"]) == len(actors):
            if kind == "speech":
                game.update(phase="vote", pending={})
            else:
                game["phase"] = "dawn" if kind == "night" else "tally"

    @staticmethod
    def check_victory(game: dict) -> bool:
        """每次淘汰后立即判定全狼出局或狼与村民人数达到平衡。"""
        wolves = len(Moderator.living_wolves(game))
        winner = None
        if not wolves:
            winner = "villagers"
        elif wolves * 2 >= len(game["alive"]):
            winner = "wolves"
        if winner:
            game.update(phase="finished", winner=winner, pending={})
            result = "村民阵营" if winner == "villagers" else "狼人阵营"
            Moderator.record_event(game, "game_over", f"{result}获胜。")
        return winner is not None

    @staticmethod
    def announce_dawn(game: dict) -> None:
        """夜间目标取多数，平票时使用当夜轮值狼人提议；教学局首夜平安。"""
        protected = game["mode"] == "teaching" and game["day"] == 1
        victim = None
        if not protected:
            counts = Counter(game["pending"].values())
            leaders = {
                seat for seat, count in counts.items() if count == max(counts.values())
            }
            wolves = Moderator.living_wolves(game)
            first = (game["day"] - 1) % len(wolves)
            victim = next(
                game["pending"][str(wolf)]
                for wolf in wolves[first:] + wolves[:first]
                if game["pending"][str(wolf)] in leaders
            )
            game["alive"].remove(victim)
        Moderator.record_event(
            game,
            "dawn",
            f"天亮了，{victim} 号出局。" if victim else "天亮了，昨夜无人出局。",
            target=victim,
        )
        game["pending"] = {}
        if not Moderator.check_victory(game):
            game["phase"] = "speech"

    @staticmethod
    def resolve_votes(game: dict) -> None:
        """同时公开本轮选票，结算出局、复投或平票无人出局。"""
        for seat, target in game["pending"].items():
            label = "复投" if game["revote"] else "投票"
            Moderator.record_event(
                game,
                "vote",
                f"{seat} 号{label}给 {target} 号。",
                actor=int(seat),
                target=target,
            )
        counts = Counter(game["pending"].values())
        leaders = sorted(
            seat for seat, count in counts.items() if count == max(counts.values())
        )
        game["pending"] = {}
        if len(leaders) == 1:
            game["alive"].remove(leaders[0])
            Moderator.record_event(
                game, "exile", f"投票结果：{leaders[0]} 号出局。", target=leaders[0]
            )
        elif not game["revote"]:
            Moderator.record_event(
                game,
                "vote_tie",
                f"平票，仅对 {'、'.join(map(str, leaders))} 号进行一次复投。",
            )
            game.update(phase="vote", revote=True, candidates=leaders)
            return
        else:
            Moderator.record_event(game, "vote_tie", "复投仍平票，今天无人出局。")
        if not Moderator.check_victory(game):
            game.update(day=game["day"] + 1, phase="night", revote=False, candidates=[])
