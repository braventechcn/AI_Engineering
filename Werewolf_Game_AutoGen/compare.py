"""在两个独立 Python 环境中运行同一初始局面的首轮，并核验投递与模型输入。"""

import argparse
import asyncio
import json
import math
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MODULE = Path(__file__).resolve().parent
PROJECTS = {"langgraph": MODULE.parent / "Werewolf_Game", "autogen": MODULE}


async def run_round(framework: str, directory: Path) -> None:
    """在所选引擎自己的进程中恢复或执行首轮，并冻结独立的两种回放。"""
    from src.game import WerewolfGame
    from src.model_client import StructuredChatClient
    from src.players import PlayerAgent
    from src.replays import summarize_usage, write_json

    config = json.loads((directory / "configuration.json").read_text())
    game_id = config["name"]
    archive = directory / framework
    if (archive / "round.json").exists():
        return
    storage = MODULE / "storage" / "comparisons" / game_id / framework
    client = (
        StructuredChatClient.from_env(
            provider=config["provider"], model=config["model"]
        )
        if config["provider"] != "local"
        else None
    )
    try:
        engine = WerewolfGame(
            storage,
            PlayerAgent(
                client,
                rag_enabled=config["rag_enabled"],
                memory_budget=config["memory_budget"],
            ),
        )
        settings = {
            "mode": "standard",
            "provider": config["provider"],
            "seed": config["seed"],
            "model": client.model if client else None,
            "rag_enabled": True,
            "rates": config["rates"],
        }
        try:
            state = engine.get_game(game_id)
        except KeyError:
            state = engine.create_game(
                "standard", config["seed"], game_id, settings=settings
            )
        if state.get("settings") != settings:
            raise ValueError("运行配置与已有存档不同，请使用独立的对照名称。")
        if (
            framework == "autogen"
            and state["day"] == 1
            and state["phase"] != "finished"
        ):
            state = await engine.run_game(game_id, rounds=1)
        else:
            # LangGraph 按动作步进，首日所有投票（含复投）结算后停止。
            while state["day"] == 1 and state["phase"] != "finished":
                state = await engine.run_game(game_id, max_steps=1)
        if state["day"] != 2 or state["phase"] != "night":
            raise ValueError("标准八人局首日采样必须冻结在第二夜行动之前。")
        full, public = (
            engine.export_replay(game_id, public=value) for value in (False, True)
        )
        write_json(archive / "referee.json", full)
        write_json(archive / "public.json", public)
        write_json(archive / "metrics.json", summarize_usage(full, config["rates"]))
        write_json(
            archive / "round.json",
            {
                "day_completed": 1,
                "next_day": state["day"],
                "next_phase": state["phase"],
                "model": settings["model"] or "scripted",
                "provider": settings["provider"],
            },
        )
        print(f"{framework}：首轮 {len(full['actions'])} 个行动已落盘。", flush=True)
    finally:
        if client is not None:
            await client.aclose()


def launch_round(framework: str, directory: Path) -> None:
    """以对应项目的 venv 和唯一模块搜索路径启动子进程，避免同名 src 相互覆盖。"""
    project = PROJECTS[framework]
    python = project / ".venv" / "bin" / "python"
    if not python.is_file():
        raise FileNotFoundError(f"请先按项目 README 创建环境：{project}")
    subprocess.run(
        [
            str(python),
            "-P",
            str(Path(__file__).resolve()),
            "--worker",
            framework,
            "--output-dir",
            str(directory),
        ],
        cwd=project,
        env={**os.environ, "PYTHONPATH": str(project)},
        check=True,
    )


def main() -> None:
    """建立可续跑的实验配置；两种框架只共享初始条件，不共享 Agent 或模型回复。"""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", default="scripted", help="独立存档及对照目录名称")
    p.add_argument("--seed", type=int, default=102)
    p.add_argument("--provider", choices=["local", "deepseek", "glm"], default="local")
    p.add_argument("--model")
    p.add_argument("--rates", type=float, nargs=3, metavar=("HIT", "MISS", "OUTPUT"))
    p.add_argument("--output-dir", type=Path, help="本次对照的输出目录")
    p.add_argument("--worker", choices=list(PROJECTS), help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.worker:
        asyncio.run(run_round(args.worker, args.output_dir))
        return
    from src.comparison import compare_rounds
    from src.replays import DATA_DIR, validate_game_id, write_json

    name = validate_game_id(args.name)
    if args.rates and any(not math.isfinite(n) or n < 0 for n in args.rates):
        p.error("单价须为非负有限数")
    directory = (args.output_dir or DATA_DIR / "comparisons" / name).resolve()
    config = {
        "name": name,
        "seed": args.seed,
        "provider": args.provider,
        "model": args.model,
        "rates": args.rates,
        "mode": "standard",
        "rag_enabled": True,
        "memory_budget": 900,
    }
    manifest = directory / "configuration.json"
    if manifest.exists() and json.loads(manifest.read_text()) != config:
        p.error("输出位置已有不同设置，请更换 --name 及输出目录")
    write_json(manifest, config)
    with ThreadPoolExecutor(max_workers=2) as workers:
        results = [
            workers.submit(launch_round, framework, directory) for framework in PROJECTS
        ]
        for future in results:
            future.result()
    report = compare_rounds(directory, config)
    write_json(directory / "comparison.json", report)
    print(
        f"对照报告：{directory / 'comparison.json'}。核验通过：{report['passed']}",
        flush=True,
    )
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
