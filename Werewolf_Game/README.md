# 多智能体狼人杀

一个由 LangGraph 编排的多轮社交推理游戏。每个座位有独立的身份、性格和可见历史。主持人依次收集夜间行动、公布死亡、组织发言、封存选票，再根据确定性规则结算。默认教学局可离线运行，标准局可使用 GLM 或 DeepSeek 驱动全部八个玩家。

## 开局与回放

在本目录运行，要求 Python 3.11 或更高版本。

```bash
uv sync --frozen --extra ui --extra test
.venv/bin/python -m cli play --mode teaching --provider local --game-id my-first-table
.venv/bin/python -m uvicorn api:app --port 8540      # 终端一
.venv/bin/python -m streamlit run app.py            # 终端二
```

也可使用 `python3 -m venv .venv` 和 `.venv/bin/python -m pip install -e '.[ui,test]'` 安装依赖。蓝色工作台按日期和事件回放公开发言、出处和票型，提供 RAG 对照与用量统计。[公开回放](http://127.0.0.1:8541/) · [API 文档](http://127.0.0.1:8540/docs)

五人教学局为 3 村民、2 狼人，首夜只讨论。八人标准局为 6 村民、2 狼人，首夜正常行动。全部狼人出局时村民获胜，狼人人数达到在场村民人数时狼人获胜。白天平票在并列候选中复投一次，再平票则无人出局。夜间意见持平由当夜轮值狼人决定。

根目录 `.env` 中的 `DEEPSEEK_API_KEY` 或 `GLM_API_KEY` 用于真实对局；相应的 `*_BASE_URL`、`*_MODEL` 支持覆盖默认配置。发牌种子只控制身份和性格，模型发言存在采样差异。

```bash
.venv/bin/python -m cli play --mode standard --provider deepseek --game-id my-match
.venv/bin/python -m cli resume my-match
```

## 架构与信息边界

| 组件 | 职责 |
| --- | --- |
| [WerewolfGame 与 GameStore](src/game.py) | LangGraph 路由各阶段。SQLite 在每个已接受动作之后保存局面和下一步游标，文件锁限定每局只有一个执行者。 |
| [Moderator](src/moderator.py) | 洗牌、生成单座位视角、校验存活状态和目标、结算胜负。同轮选票在计票时一起公开。 |
| [PlayerAgent](src/players.py) | 组合身份、性格和当前决策所需的材料。狼人可以私下商议，村民通过公开证据提问；可校验动作由 Pydantic 定义。 |
| [EventMemory](src/memory.py) | 先按对局、座位与时刻限定信息，再融合关键词、局内词频权重、同义概念、座位和轮次。最近历史与 RAG 共用相同字符预算。 |
| [回放与用量](src/replays.py) | 将公开事件与裁判存档分别写入；统计模型实报的 token、缓存命中、重试与耗时。 |

公开发言和已揭晓选票使用 `E` 编号，狼队夜聊和个人笔记使用独立的私有编号。角色卡和狼队关系直接进入对应玩家的视角。个人猜测保留为该座位的笔记。公开引用须指向已经发生且实际进入本次提示的公开事件。重开新局会重新发牌，不继承上一局的身份和猜测。

## 实验与调试

命令会在仓库根目录 `data/werewolf_game/replays/<game-id>/` 生成 `public.json`、`referee.json` 和 `metrics.json`。裁判存档保存动作前视角、实际提示、简短依据、模型调用和主持人结算。用下列命令在本机查看裁判记录，按座位和行动追溯；公开 API 只提供观众数据。

```bash
WEREWOLF_REFEREE_VIEW=1 .venv/bin/python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8542
```

从同局第二天的村民视角抽取问题，对照两种记忆策略。默认将冻结场景和两组原始结果写入 `data/werewolf_game/evaluation/`。一个样例衡量特定决策点的证据使用，阵营胜率需要独立的多局实验。

```bash
.venv/bin/python -m src.evaluation --provider glm --budget 420 \
  --replay ../data/werewolf_game/replays/my-match/referee.json \
  --public-replay ../data/werewolf_game/replays/my-match/public.json
.venv/bin/python -m pytest -q
```

用量面板提供请求数、输入输出 token、平均及 P95 时延。开局可传 `--rates HIT MISS OUTPUT`，按每百万 token 的人民币单价估算费用，计入重试。云端服务没有公开单次推理的 GPU 配置；本机检索与回放使用 CPU。若评估自行部署所需显存，权重下界约为参数量乘以每参数字节数，另需给 KV cache 和运行时留空间。每次检索对可见的事件排序，排序开销随事件数 N 按 O(N log N) 增长。裁判存档保存逐次观察，长局的历史副本可增长至平方规模。
