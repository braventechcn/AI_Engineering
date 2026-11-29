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
    def create_game(
        mode: str,
        seed: int,
        game_id: str,
        *,
        special_roles: tuple[str, ...] | list[str] = (),
    ) -> dict:
        """分别随机分配身份与性格，记录开局规则。"""
        if mode not in ("teaching", "standard"):
            raise ValueError("mode 须为 teaching（五人）或 standard（八人）")
        chosen = set(special_roles)
        if not chosen <= {"seer", "witch", "hunter"} or len(chosen) != len(
            special_roles
        ):
            raise ValueError("特殊角色只能从 seer、witch、hunter 中选择，且不可重复")
        if chosen and mode != "standard":
            raise ValueError("可选特殊角色仅适用于标准八人局")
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
        if chosen:
            roles = [r for r in ("seer", "witch", "hunter") if r in chosen]
            seats = rng.sample(
                [p["seat"] for p in players if p["role"] == "villager"], len(roles)
            )
            for role, seat in zip(roles, seats, strict=True):
                players[seat - 1]["role"] = role
            game["special_roles"] = roles
            if "seer" in chosen:
                night_rule += (
                    "狼队行动后，预言家每晚可查验其他存活玩家的好人或狼人阵营。"
                )
            if "witch" in chosen:
                game["witch_potions"] = ["heal", "poison"]
                night_rule += "女巫在狼队与查验阶段后行动；解药和毒药各一瓶，每夜至多使用一瓶。有解药才知刀口，不可自救，可毒任一存活席。"
            if "hunter" in chosen:
                night_rule += "猎人遭狼袭或被投出后可向一名存活玩家开枪，也可弃枪；中毒时无法开枪。同夜狼袭与中毒均命中按中毒处理。结算猎枪后判胜。"
            night_rule += "天亮同时公布出局者。"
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
    def publish_turn(game: dict) -> None:
        """将完整的公开节点与玩家行动一同提交，夜间私聊和未揭晓选票不影响游标。"""
        if "public_turn" not in game or game["phase"] == "hunter":
            return
        # 若猎人尚可反击，维持上一次公告；开枪或弃枪后再一起公开并判胜。
        cursor = next(
            e["id"] for e in reversed(game["events"]) if e["audience"] is None
        )
        if cursor != game["public_turn"].get("cursor"):
            game["public_turn"] = {
                "cursor": cursor,
                "day": game["day"],
                "phase": game["phase"],
                "alive": list(game["alive"]),
                "winner": game["winner"],
            }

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
        if kind == "hunter":
            return game["pending_hunter"], list(game["alive"])
        if kind in ("seer", "witch"):
            seat = next(
                p["seat"]
                for p in game["players"]
                if p["role"] == kind and p["seat"] in game["alive"]
            )
            if kind == "seer":
                return seat, [s for s in game["alive"] if s != seat]
            options = Moderator.player_view(game, seat).witch_options()
            return seat, sorted({s for seats in options.values() for s in seats})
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
        if game["phase"] != kind or Moderator.next_player(game, kind) != (
            view.seat,
            legal_targets,
        ):
            raise ValueError("行动阶段、席位或候选目标与主持人状态不符")
        if kind == "witch":
            action.validate_witch_choice(
                Moderator.player_view(game, view.seat).witch_options()
            )
        elif action.potion is not None:
            raise ValueError("只有女巫用药阶段可以指定 potion")
        if kind in ("night", "vote", "seer") and action.target not in legal_targets:
            raise ValueError(f"{view.seat} 号提交了非法目标")
        if (
            kind == "hunter"
            and action.target is not None
            and action.target not in legal_targets
        ):
            raise ValueError("猎人只能射击存活席位，或将 target 留空表示弃枪")
        if kind in ("speech", "night") and not action.text.strip():
            raise ValueError("发言或夜间讨论不能为空")
        if kind == "speech":
            action.target = None
        citable = {
            e.id
            for e in view.events
            if kind in ("night", "seer", "witch") or e.audience is None
        }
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
        if kind not in ("seer", "witch", "hunter"):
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
        elif kind == "seer":
            role = next(
                p["role"] for p in game["players"] if p["seat"] == action.target
            )
            camp = "狼人" if role == "wolf" else "好人"
            Moderator.record_event(
                game,
                "seer_result",
                f"查验结果：{action.target}号是{camp}。",
                actor=view.seat,
                target=action.target,
                audience=[view.seat],
            )
        elif kind == "witch":
            if action.potion != "pass":
                game["witch_potions"].remove(action.potion)
                game["night_potion"] = {
                    "potion": action.potion,
                    "target": action.target,
                }
            remedy = {"heal": "使用解药", "poison": "使用毒药", "pass": "未用药"}[
                action.potion
            ]
            Moderator.record_event(
                game,
                "witch_action",
                remedy + (f"，目标{action.target}号。" if action.target else "。"),
                actor=view.seat,
                target=action.target,
                audience=[view.seat],
            )
        elif kind == "hunter" and action.target is not None:
            game["alive"].remove(action.target)
            Moderator.record_event(
                game,
                "hunter_shot",
                f"猎人{view.seat}号开枪，{action.target}号出局。",
                actor=view.seat,
                target=action.target,
            )
        if action.reason.strip():
            Moderator.record_event(
                game, "note", action.reason, actor=view.seat, audience=[view.seat]
            )
        if kind == "hunter":
            game.pop("pending_hunter")
            Moderator._finish_eliminations(game, [], game.pop("after_hunter"))
        elif kind in ("seer", "witch") or (
            kind == "night"
            and len(game["pending"]) == len(Moderator.living_wolves(game))
        ):
            Moderator._advance_night(game)
        elif kind in ("speech", "vote") and len(game["pending"]) == len(game["alive"]):
            if kind == "speech":
                game.update(phase="vote", pending={})
            else:
                game["phase"] = "tally"

    @staticmethod
    def _wolf_target(game: dict) -> int:
        """计算本夜刀口；同票时从轮值狼人开始，取首个处于多数的提议。"""
        counts = Counter(game["pending"].values())
        leaders = {
            seat for seat, count in counts.items() if count == max(counts.values())
        }
        wolves = Moderator.living_wolves(game)
        first = (game["day"] - 1) % len(wolves)
        return next(
            game["pending"][str(wolf)]
            for wolf in wolves[first:] + wolves[:first]
            if game["pending"][str(wolf)] in leaders
        )

    @staticmethod
    def _advance_night(game: dict) -> None:
        """依次唤醒仍在场的神职。尚未结算的刀口不改变参与资格。"""
        stages = ("night", "seer", "witch")
        for stage in stages[stages.index(game["phase"]) + 1 :]:
            seat = next(
                (
                    p["seat"]
                    for p in game["players"]
                    if p["role"] == stage and p["seat"] in game["alive"]
                ),
                None,
            )
            if seat is None:
                continue
            game["phase"] = stage
            if stage == "witch":
                potions = list(game["witch_potions"])
                target = Moderator._wolf_target(game) if "heal" in potions else None
                labels = {"heal": "解药", "poison": "毒药"}
                stock = "、".join(labels[p] for p in potions) or "无"
                detail = (
                    f"今晚狼队选择了{target}号。"
                    if target
                    else "解药已用，本夜不告知狼队目标。"
                )
                Moderator.record_event(
                    game,
                    "witch_status",
                    f"剩余药水：{stock}。{detail}",
                    audience=[seat],
                    target=target,
                    potions=potions,
                )
            return
        game["phase"] = "dawn"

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
        deaths = set() if protected else {Moderator._wolf_target(game)}
        poisoned = None
        if remedy := game.pop("night_potion", None):
            if remedy["potion"] == "heal":
                deaths.discard(remedy["target"])
            else:
                poisoned = remedy["target"]
                deaths.add(poisoned)
        game["alive"] = [seat for seat in game["alive"] if seat not in deaths]
        eliminated = sorted(deaths)
        victim = eliminated[0] if len(eliminated) == 1 else None
        summary = "、".join(map(str, eliminated))
        Moderator.record_event(
            game,
            "dawn",
            f"天亮了，{summary} 号出局。" if deaths else "天亮了，昨夜无人出局。",
            target=victim,
            eliminated_seats=eliminated if len(eliminated) > 1 else None,
        )
        game["pending"] = {}
        Moderator._finish_eliminations(game, deaths - {poisoned}, "speech")

    @staticmethod
    def _finish_eliminations(game: dict, eligible_hunters, next_phase: str) -> None:
        """先发给被狼袭或放逐的猎人最后一次行动，再统一判胜并前进。"""
        hunter = next(
            (
                p["seat"]
                for p in game["players"]
                if p["role"] == "hunter" and p["seat"] in eligible_hunters
            ),
            None,
        )
        if hunter is not None:
            game.update(phase="hunter", pending_hunter=hunter, after_hunter=next_phase)
        elif not Moderator.check_victory(game):
            if next_phase == "night":
                game.update(day=game["day"] + 1, revote=False, candidates=[])
            game["phase"] = next_phase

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
        Moderator._finish_eliminations(
            game, leaders if len(leaders) == 1 else [], "night"
        )
