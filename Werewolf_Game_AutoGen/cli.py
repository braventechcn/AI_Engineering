"""运行、恢复对局，并导出公开回放、裁判记录和模型用量。"""

import argparse
import asyncio
import json
import math
import secrets
from pathlib import Path
from uuid import uuid4

from src.game import GameStore, WerewolfGame
from src.model_client import StructuredChatClient
from src.players import PlayerAgent
from src.replays import DATA_DIR, summarize_usage, validate_game_id, write_json

STORAGE = Path(__file__).resolve().parent / "storage"


def parse_args() -> argparse.Namespace:
    """将新局设置与恢复入口分开，恢复时沿用建局模型和规则。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--storage", type=Path, default=STORAGE)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    commands = parser.add_subparsers(required=True, dest="command")
    play = commands.add_parser("play", help="开新局")
    play.add_argument("--game-id", default=None)
    play.add_argument("--mode", choices=["teaching", "standard"], default="teaching")
    play.add_argument(
        "--provider", choices=["local", "glm", "deepseek"], default="local"
    )
    play.add_argument("--model", help="覆盖根目录 .env 中的模型配置")
    play.add_argument("--seed", type=int, help="固定发牌和性格分配，默认每局随机")
    play.add_argument(
        "--roles",
        nargs="+",
        choices=["seer", "witch", "hunter"],
        default=[],
        help="标准八人局可选身份，每种替换一名普通村民",
    )
    play.add_argument("--no-rag", action="store_true")
    play.add_argument(
        "--rates",
        type=float,
        nargs=3,
        metavar=("HIT", "MISS", "OUTPUT"),
        help="每百万 token 的人民币估算单价，依次为缓存命中输入、未命中输入和输出",
    )
    resume = commands.add_parser("resume", help="从已保存动作继续并导出回放")
    resume.add_argument("game_id")
    for command in (play, resume):
        command.add_argument("--rounds", type=int, help="在指定游戏日计票结算后暂停")
    args = parser.parse_args()
    if args.rounds is not None and args.rounds < 1:
        parser.error("--rounds 必须为正数")
    return args


async def run(args: argparse.Namespace) -> None:
    """将终局或指定日的结算结果导出，恢复时从最近提交的行动继续。"""
    game_id = validate_game_id(args.game_id or uuid4().hex)
    settings_path = args.storage / "settings" / f"{game_id}.json"
    if args.command == "play":
        if (
            settings_path.exists()
            or (args.data_dir / "replays" / game_id / "public.json").exists()
        ):
            raise ValueError("对局编号已存在，请用 resume 或另选编号")
        if args.rates and any(
            not math.isfinite(rate) or rate < 0 for rate in args.rates
        ):
            raise ValueError("模型单价必须是非负有限数")
        settings = {
            "mode": args.mode,
            "special_roles": args.roles,
            "provider": args.provider,
            "model": args.model,
            "seed": args.seed if args.seed is not None else secrets.randbits(63),
            "rag_enabled": not args.no_rag,
            "rates": args.rates,
        }
    else:
        saved_game = GameStore(args.storage).load(game_id)
        settings = saved_game.get("settings")
        if settings is None:
            # 早期存档将启动配置保存在单独的文件中。
            settings = json.loads(settings_path.read_text(encoding="utf-8"))
    provider = settings["provider"]
    client = (
        None
        if provider == "local"
        else StructuredChatClient.from_env(provider=provider, model=settings["model"])
    )
    try:
        if client is not None:
            settings["model"] = client.model
        agent = PlayerAgent(client, rag_enabled=settings["rag_enabled"])
        game = WerewolfGame(args.storage, agent)
        if args.command == "play":
            game.create_game(
                mode=settings["mode"],
                seed=settings["seed"],
                game_id=game_id,
                settings=settings,
                special_roles=settings["special_roles"],
            )
        print(f"对局 {game_id} · {settings['mode']} · {provider}", flush=True)
        await game.run_game(game_id, rounds=args.rounds)
        archive = args.data_dir / "replays" / game_id
        full = game.export_replay(game_id, public=False)
        public = game.export_replay(game_id, public=True)
        if args.rounds is None and full["winner"] is None:
            raise RuntimeError("未到终局，当前状态已持久化")
        metrics = summarize_usage(full, settings["rates"])
        # 观众索引以 public.json 为入口，最后发布。
        write_json(archive / "referee.json", full)
        write_json(archive / "metrics.json", metrics)
        write_json(archive / "public.json", public)
        result = full["winner"] or f"暂停于第 {full['day']} 天开始"
        print(f"{result} · {metrics['model_calls']} 次模型请求 · {archive}")
    finally:
        if client is not None:
            await client.aclose()


if __name__ == "__main__":
    asyncio.run(run(parse_args()))
