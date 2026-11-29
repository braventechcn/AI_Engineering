# 狼人杀对局验证

## 两种编排的首轮对照

八人普通牌组，种子 102。两个引擎分别完成两次狼队夜间行动、七人公开发言和七张密封选票，计票后冻结。确定性玩家在两版中产生了相同的行动和公开事件。真实组分别调用 DeepSeek Flash，发言与投票允许分化。

| 真实首轮 | LangGraph | AutoGen |
| --- | ---: | ---: |
| 模型请求 | 16 | 16 |
| 含夜聊的村民模型请求 | 0 / 10 | 0 / 10 |
| 含本轮未揭选票的投票请求 | 0 / 7 | 0 / 7 |
| 输入与输出 token 合计 | 15,350 | 15,146 |

LangGraph 由主持人从账本构建座位视图。AutoGen 按地址投递，记录 173 条接收回执，包括只到狼席的 4 条夜聊投递、只到主持人的 7 张密封票、全部收齐后发往 7 个在场座位的 49 条揭票投递。选票反事实测试单独替换第一位玩家的目标和私有笔记，其余四位投票前经过 SDK 发送的完整消息保持相同。[脚本对照](comparisons/scripted/comparison.json) · [真实对照](comparisons/live/comparison.json)

## 可选角色与回放

- 五人教学局在第 2 天结束。八人扩展局的 8 种角色组合分别经两个项目的 API 开局并运行到终局。规则测试覆盖猎人遭狼袭、被放逐、被毒、同夜刀毒、开枪、弃枪与开枪后判胜。[教学回放](replays/teaching-five/public.json)
- 相同种子 2 的三神职脚本局中，两版产生相同的 35 个行动和 79 个事件。第二天同时公布 2、3 号出局；5 号猎人随后被放逐，开枪带走 6 号。AutoGen 额外记录 340 条回执。[AutoGen 公开回放](replays/advanced-table/public.json) · [LangGraph 公开回放](../werewolf_game/replays/advanced-table/public.json)
- 三神职 DeepSeek 八人局在第 3 天由好人获胜。预言家两次查验，女巫首夜救下 4 号，猎人生还。45 个获准行动共用 54 次模型请求、65,047 token，含 9 次未通过结构化动作校验的请求。首次出现连续漏填药物动作后明确了女巫的专用 JSON 格式，从原座位恢复。[公开回放](replays/special-live/public.json) · [裁判记录](replays/special-live/referee.json) · [用量与时延](replays/special-live/metrics.json)
- 在公开回放开局，所有座位均为暗牌。沿时间轴可见已公开开枪的猎人；在终局主动亮牌后才展示所有座位的身份。[开局牌桌](screenshots/desktop-opening.png) · [终局亮牌](screenshots/desktop-revealed.png) · [手机牌桌](screenshots/mobile-table.png)

## 固定场景的 RAG 对照

八人基础组真实对局继续到终局后，冻结第 2 天 1 号村民发言前的视图。两组均使用 GLM-5.4，每组最多 420 个记忆字符。仅按最近历史能取到 3 号的公开选票，命中 1/2 件标注证据。开启检索后同时找到 3 号的原话和选票，命中并引用 2/2 件，发言人与投票归属均通过检查。该样例衡量一个决策点的证据使用。[冻结场景](evaluation/day2_scene.json) · [两组提示、回答与评分](evaluation/rag_comparison.json)
