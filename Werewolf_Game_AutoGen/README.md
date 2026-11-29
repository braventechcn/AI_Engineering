# 月夜狼人杀 · AutoGen Core

每个座位与主持人都是独立的 `RoutedAgent`。玩家从自己的收件箱检索历史，以定向消息提交发言和选票。 两种编排实现使用相同的游戏规则、决策提示和公开回放结构。

## 启动

在本目录运行，使用 Python 3.11 或更高版本。两个终端分别启动 API 和牌桌。

```bash
uv sync --frozen --extra ui --extra test
.venv/bin/python -m uvicorn api:app --host 127.0.0.1 --port 8550
.venv/bin/python -m streamlit run app.py
```

在大厅的「新游戏」选择人数、特殊角色、玩家模型和 RAG 记忆方式。点击「开始新游戏」只分配身份和座位。你担任主持人，页面分别提供夜间行动、逐人发言与密封投票的推进按钮，选票收齐后统一揭晓。刷新当前链接或从「继续对局」返回，可接着同一进度主持。终局自动归档到「历史回放」，按阵容、归档时间和胜负查看。[游戏页面](http://127.0.0.1:8551/) · [API 文档](http://127.0.0.1:8550/docs)

网页可选 GLM、DeepSeek 或本地脚本。同一局的所有座位使用选定的模型，RAG 开关独立保存。开启时按当前问题检索本席可见记录，关闭时读取最近历史。

- **本局发言证据**在终局开放。全局表按发言统计召回、读入、引用次数。选择某次白天发言或已揭晓的投票，可展开来源原文。远程玩家的读入记录来自本次成功模型请求中的历史文本。打开证据页面无需调用模型。
- **RAG 对照**从本局第二天冻结一名村民的视图，在相同字符预算下分别开、关检索，比较证据命中。评估结果保存在 `data/werewolf_game_autogen/evaluation/<game-id>/`。

命令行支持脚本、GLM 和 DeepSeek。真实对局从仓库根目录 `.env` 读取 `GLM_API_KEY` 或 `DEEPSEEK_API_KEY` 及对应的 `*_MODEL`、`*_BASE_URL`。省略 `--roles` 可使用普通牌组。

```bash
.venv/bin/python -m cli play --mode teaching --provider local --game-id first-table
.venv/bin/python -m cli play --mode standard --roles seer witch hunter --provider deepseek --game-id special-table
.venv/bin/python -m cli resume special-table
```

单局命令可传 `--rounds 1`，在首日计票及必要的复投结束后暂停。用同一编号执行 `resume` 即可继续。

## 牌局与桌规

五人教学局固定为两狼三民，首夜只相认和讨论。八人标准局固定为两狼六好人。每张特殊身份替换一名普通村民，三张牌可以任意组合。

| 身份 | 行动 | 可见范围与结算 |
| --- | --- | --- |
| 🐺 狼人 | 夜间商议一个袭击目标 | 夜聊仅狼队可见，意见持平由当夜轮值狼人决定。 |
| 🏮 村民 | 白天发言和投票 | 每人只读公开历史和自己的笔记。本轮所有选票收齐后一起公开。 |
| 🔮 预言家 | 每夜查验一位其他存活玩家 | 只有预言家收到好人或狼人的阵营结果。 |
| ⚗️ 女巫 | 解药与毒药各一瓶，每夜最多用一瓶，可跳过 | 持有解药时获知刀口，只能救当夜被袭击的他人。狼刀与毒药在天亮同时结算。 |
| 🏹 猎人 | 遭狼刀或被公投出局时，可选择一名存活玩家开枪，也可弃枪 | 中毒时无法开枪，同夜刀毒重合按中毒处理。开枪公开猎人和目标，弃枪保密。 |

本桌夜序为狼队、预言家、女巫、天亮。猎人有开枪权时先结算技能，再判胜。所有狼人出局则好人获胜。存活狼数达到或超过好人数则狼人获胜。白天平票复投一次，再平票无人出局。阵营查验、禁止自救、暗牌和人数判胜均按本桌约定执行。原版身份牌、药水及猎人触发条件见[发行方规则书](https://www.zygomatic-games.com/wp-content/uploads/2020/04/werewolvesofmillershollow_en_rules_compressed.pdf)。

## 架构与验证

| 入口 | 职责 |
| --- | --- |
| [WerewolfGame](src/game.py) · [SeatAgent / ModeratorAgent](src/communication.py) | 注册每局的座位与主持人，提交行动前校验消息来源。接收端回执记录收发双方、事件和投票轮次，重启从已确认的投递恢复。 |
| [Moderator](src/moderator.py) | 管理角色、药量和阶段游标，校验合法目标、同时结算夜间死亡并封存本轮投票。 |
| [PlayerAgent](src/players.py) · [EventMemory](src/memory.py) | 组合身份卡、性格、局面和检索到的事件，按座位、受众与时间限制可用证据。 |
| [回放与用量](src/replays.py) · [RAG 评估](src/evaluation.py) | 导出公开事件、裁判记录和成本指标。在冻结的第二天发言上，用同一字符预算比较最近历史与检索。 |

回放在仓库根目录 `data/werewolf_game_autogen/replays/<game-id>/`。公开接口只返回观众可见的材料。终局亮牌接口只返回座号和身份。完整提示、简短决策依据与私聊保存在本地裁判档案。可设置 `AUTOGEN_WEREWOLF_REFEREE_VIEW=1` 并绑定回环地址打开裁判复盘。用量面板区分请求次数、重试、token 和时延，开局传 `--rates HIT MISS OUTPUT` 可按每百万 token 的人民币单价估算费用。云服务未披露的 GPU 时间记为空。每次检索对本席可见的 N 条事件排序，开销为 O(N log N)。逐步保存完整观察的裁判档案在长局中可能按行动数的平方增长。

```bash
.venv/bin/python -m pytest -q
.venv/bin/python -m src.evaluation --provider glm --budget 420 \
  --replay ../data/werewolf_game_autogen/replays/special-table/referee.json \
  --public-replay ../data/werewolf_game_autogen/replays/special-table/public.json
```

## 与 LangGraph 对照

在两个项目分别安装依赖后，从本目录启动独立子进程。对照固定八人基本牌组、种子、性格、记忆预算和模型，保留初投与必要的复投，停止在第二夜行动前。

```bash
.venv/bin/python -m compare --name my-scripted --provider local --seed 102
.venv/bin/python -m compare --name my-live --provider deepseek --seed 102
```

两版各自调用模型，生成内容可能不同。用脚本对照可以检验相同决策是否产生相同的公开事件。报告同时核对真实提示、密封选票和 AutoGen 接收回执，输出至 `data/werewolf_game_autogen/comparisons/<name>/`，页面的「框架对照」展示汇总。每次公开事件向当时所有可接收席位投递一次，狼聊只投给狼席。投递回执数与模型调用数单独计量。[AutoGen Core 消息机制](https://microsoft.github.io/autogen/stable/user-guide/core-user-guide/framework/message-and-communication.html)
