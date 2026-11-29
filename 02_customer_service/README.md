# 订单客服与热更新

面向本地合成订单的客服服务。用户可以跨轮查询物流、申请退款和开具演示发票。每条会话固定使用创建时的模型和插件版本。

## 架构

| 阶段 | 核心实现 |
| --- | --- |
| 基础对话 | `IntentRecognitionService.recognize_intent()` 把一轮输入转换成含意图和槽位的 `IntentResult`。识别链由 LangChain 提示词、模型和 JSON 解析器组成。日期使用请求所在的上海日历日，十位订单号从用户原话校验。[意图识别](src/intent_recognition.py) |
| 多轮办理 | `CustomerServiceWorkflow.handle_message()` 用 LangGraph 编排补参、查单、退款确认与开票。节点通过 `ConversationState` 传递本轮识别结果与待办事项。SQLite 在同一事务中保存本轮结果、业务记录和会话状态。相同消息重试时复用 `request_id`。[工作流](src/workflow.py) · [订单存储](src/orders.py) |
| 发布与监控 | `ReleaseManager` 将意图识别链与开票插件打包为一个 `ServiceRelease`。新模型通过意图探测、新插件通过模拟开票后，原子切换活动版本。历史配置和插件源码按版本保存，支持重启恢复和手动回滚。[版本管理](src/releases.py) · [REST 接口](api.py) |

## 启动

在本目录执行。使用 Python 3.11 或更高版本，`uv` 可按锁文件安装依赖。

```bash
uv sync --frozen --extra ui --extra test
.venv/bin/python -m scripts.seed_data
.venv/bin/python -m uvicorn api:app --port 8520   # 终端一
.venv/bin/python -m streamlit run app.py          # 终端二
```

使用标准 `venv` 时，也可依次执行 `python3 -m venv .venv` 和 `.venv/bin/python -m pip install -e '.[ui,test]'`，再执行上面的数据生成与启动命令。

种子位于仓库根目录 `data/customer_service/orders.json`。默认 `support-v1` 为可离线复现意图和槽位的规则模型。使用云端模型时，在仓库根目录 `.env` 填入相应渠道的密钥和服务地址。默认业务库和版本库保存在本目录 `storage/`。[客服页面](http://127.0.0.1:8521/) · [API 文档](http://127.0.0.1:8520/docs)

## 办理与发布

使用演示客户 `demo-user`。先发送“我昨天下的单”，再回复 `1234567890`，可以查看实际存储的订单与物流。退款可用订单 `1234567891`，系统在补齐原因并收到确认后创建申请。发票可用订单 `1234567892`。

首次启动会生成 `storage/runtime.json` 和插件模板 `storage/plugins/invoice.py`。将配置保存为以下内容即可发布新的本地模型并启用开票。

```json
{"model": {"provider": "local", "model": "support-v2"}, "invoice_plugin": "invoice.py"}
```

后台默认每 2 秒检查配置及插件文件。更新后新会话使用新版本，旧会话可继续办理原业务。把模型改为 `{"provider":"dashscope","model":"qwen-plus"}` 可使用真实模型，或选择已配置的 OpenAI、GLM 或 DeepSeek 渠道。插件目录用于部署者维护的可信 Python 代码。

## 部署与验证

准备上述订单数据后，在本目录运行 `docker compose up --build -d` 启动单实例 API 与页面。Compose 将 `storage/` 挂载到宿主机。通过 `GET /health` 查看活动版本与降级状态，`GET /v1/metrics` 查看消息耗时、工具调用和失败次数。管理接口提供立即检查和回滚，适合本机或受信网络部署。

```bash
.venv/bin/python -m pytest -q tests/test_intent_recognition.py
.venv/bin/python -m pytest -q tests/test_workflow.py
.venv/bin/python -m pytest -q tests/test_releases.py
```

热更新用例在 v1 留下一笔待确认退款，发布 v2 并重建服务实例，分别核对旧会话的退款、新会话的发票与重复提交结果。[发布回归测试](tests/test_releases.py)
