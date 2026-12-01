## FastAPI 基础：将客服对话封装为 HTTP 接口

### 一、HTTP 请求与响应

**FastAPI** 是用 Python 编写 Web API 的框架。客户端发来一条 HTTP 请求，FastAPI 根据请求的方法和路径找到对应的 Python 函数，将请求数据交给函数，再把返回值写入 HTTP 响应。

以用户发送“你好”为例，这个接口约定了以下内容：

| HTTP 中的组成部分 | 本例的值 | 用途 |
| --- | --- | --- |
| 请求方法 | `POST` | 提交一条消息。每次成功提交都会新增一轮对话 |
| 请求路径 | `/chat` | 指定要访问的聊天接口 |
| 请求头 | `Content-Type: application/json` | 告诉服务端，请求体使用 JSON 格式 |
| 请求体 | `{"session_id":"demo","message":"你好"}` | 携带会话编号和本轮用户消息 |
| 响应状态码 | `200` | 表示服务端成功处理了请求 |
| 响应体 | `{"session_id":"demo","reply":"您好！"}` | 返回会话编号和客服回复，实际措辞由模型生成 |

### 二、应用与路由

**应用实例**代表整个 Web 应用。**路由**建立“HTTP 方法 + 路径”到 Python 函数的映射。先看项目中最短的一条路由，它完整展示了一个接口的定义。[routes.py](routes.py)

```python
@router.post("/welcome", response_model=WelcomeResponse)
async def welcome(body: WelcomeRequest) -> WelcomeResponse:
    return WelcomeResponse(reply=f"您好，{body.name}！欢迎使用智能客服。")
```

- `@router.post("/welcome", ...)` 是装饰器，将处理函数登记为 `POST /welcome`。客户端访问的路径由装饰器决定。
- `body: WelcomeRequest` 声明这个接口接收的数据结构。客户端发送 `{"name":"张三"}`，函数通过 `body.name` 读取姓名。
- `response_model=WelcomeResponse` 声明响应结构。FastAPI 按该结构校验、序列化返回值，客户端最终收到 `{"reply":"您好，张三！欢迎使用智能客服。"}`。

本项目用 `router = APIRouter()` 把接口组织在一起。在入口中，`app = FastAPI(...)` 创建应用，`app.include_router(router)` 将这些路由注册到应用。只有注册到应用的路由才能通过该应用访问。[main.py](main.py) · [FastAPI 多文件应用](https://fastapi.tiangolo.com/tutorial/bigger-applications/)

### 三、请求体与数据校验

**请求模型**用 Python 类描述客户端必须提供哪些字段、每个字段接受什么值。本例使用 Pydantic 的 `BaseModel` 定义 `ChatRequest`。FastAPI 看到函数参数声明为 `body: ChatRequest`，便从 JSON 请求体读取数据并进行校验。[schemas.py](schemas.py) · [FastAPI 请求体](https://fastapi.tiangolo.com/tutorial/body/)

| 字段 | 规则 | 校验后的读取方式 |
| --- | --- | --- |
| `session_id` | 必填字符串，去掉首尾空白后长度为 1～100 | `body.session_id` |
| `message` | 必填字符串，去掉首尾空白后长度为 1～4000 | `body.message` |

例如，客户端发送 `{"session_id":"demo","message":"   "}` 时，去掉空白后的消息长度为零。FastAPI 会在进入 `chat()` **之前**返回 HTTP 422。响应体的 `detail` 数组说明校验失败的原因，其中 `loc` 指向 `["body","message"]`。这次请求不会调用模型。

### 四、异步处理与应用生命周期

`chat(body: ChatRequest, request: Request)` 的两个参数来源不同。**`body`** 是通过校验的业务数据；**`request`** 是 FastAPI 提供的 HTTP 请求对象，可以用 `request.app` 访问当前应用。客户端只发送 `session_id` 和 `message`。

**应用生命周期**描述进程启动、处理请求和关闭的过程。本例在 `lifespan` 的 `yield` 之前创建 `ChatService`，保存在 `app.state.chat_service`。因此，同一进程中的多个请求能访问同一份会话记录。若把服务对象放在处理函数里每次重新创建，第二轮请求就找不到第一轮保存的姓名。

**异步处理**用在等待模型回复这一步。下面三行是聊天接口的成功路径。[routes.py](routes.py)

```python
service = request.app.state.chat_service
reply = await service.generate_reply(body.session_id, body.message)
return ChatResponse(session_id=body.session_id, reply=reply)
```

`async def` 定义可暂停和恢复的处理函数。`await` 等待模型网络响应期间，事件循环可以处理其他请求。聊天服务按 `session_id` 读取历史，同一会话使用一把锁，使下一轮能读到上一轮写回的结果。会话保存在进程内存中，重启会清空，多进程运行时各进程有各自的记录。[chat_service.py](chat_service.py)

### 五、响应与错误处理

**响应模型** `ChatResponse` 定义成功时返回的 `session_id` 和 `reply`。**HTTP 状态码**帮助客户端区分这次调用的结果。

| 状态码 | 本例中发生了什么 | 由谁处理 |
| --- | --- | --- |
| `200` | 消息有效，客服已生成回复 | 路由返回 `ChatResponse`，FastAPI 将其转成 JSON |
| `422` | 请求缺少字段，或字段未通过校验 | FastAPI 在执行路由函数前返回校验错误 |
| `502` | 模型 API 调用失败，或模型返回空文本 | 业务层抛出 `ChatServiceError`，路由用 `HTTPException` 转成 HTTP 错误响应 |

#### 应用组装与业务分层

**启动时组装对象。** [main.py](main.py) 的 `lifespan` 中有一行 `app.state.chat_service = ChatService(build_chat_chain())`。把它展开，三个对象之间的关系就很清楚：

```python
chain = build_chat_chain()       # 定义一轮回复如何生成，此时还没有用户请求
service = ChatService(chain)     # 服务持有这条链，同时管理各个会话的历史
app.state.chat_service = service # 让路由能取得这个进程内共享的服务实例
```

把已经创建好的链通过构造函数传给服务，叫作**构造函数依赖注入**。入口负责选择具体的链，服务只需知道怎样调用它。在测试中，也可以传入一个返回固定文本的链，单独验证会话隔离、历史裁剪和失败后是否写入历史。

**请求到来时执行业务。** 假设会话 A 已经说过“我叫张三”，现在又问“我叫什么名字？”：

| 层次 | 本轮拿到什么 | 本轮负责什么 |
| --- | --- | --- |
| HTTP 接口层 · [routes.py](routes.py) | 校验后的 `session_id` 和 `message` | 取出共享服务，调用 `generate_reply()`，把结果或错误映射为 HTTP 响应 |
| 应用服务层 · [chat_service.py](chat_service.py) | 会话 A 的编号和本轮问题 | 按编号取历史、给会话加锁、把历史和问题交给链；成功后成对保存本轮问答 |
| 模型调用层 · [chat_chain.py](chat_chain.py) | `{"history": [...], "message": "我叫什么名字？"}` | 用模板排列系统指令、历史消息和本轮问题，调用模型并提取文本 |

注意两层的输入：服务收到的是 **会话编号**，链收到的是 **已经取出的历史消息**。链因此可以复用于命令行或其他接口。返回时沿相反方向传递：链给服务一个字符串，服务保存问答并返回字符串，路由再构造 `ChatResponse`。

**何时拆文件。** 小项目可以将 `build_chat_chain()` 和 `ChatService` 放在同一个模块，入口从该模块导入两者。合并文件只改变导入路径；只要服务仍接收一条链，就仍可分别测试这两项职责。项目扩大后，可以根据变化发生在哪里决定拆分：修改客服提示词只涉及链；调整保留轮数或并发顺序只涉及会话服务；修改响应 JSON 则涉及路由和数据模型。如果以后多个服务都需要读写 Redis 会话，再为这项共享职责划出独立模块。

### 六、一次真实请求

**Uvicorn** 是运行 FastAPI 应用的服务器，负责监听网络端口。从仓库根目录执行：

```bash
.venv/bin/python -m uvicorn fastapi_service_demo.main:app --app-dir 02_agent_basic --reload
```

`fastapi_service_demo.main:app` 表示加载该模块中的 `app` 对象。服务启动后可打开 [本机交互文档](http://127.0.0.1:8000/docs)。FastAPI 根据路由和数据模型生成 OpenAPI 接口描述，`/docs` 将它展示为可直接发请求的页面。

也可以用下面的命令观察 HTTP 响应。先用固定欢迎语核对结果，再向聊天接口发送两轮消息。`curl -i` 会同时显示状态码、响应头和响应体。

```bash
curl -i -X POST http://127.0.0.1:8000/welcome -H 'Content-Type: application/json' \
  -d '{"name":"张三"}'

curl -i -X POST http://127.0.0.1:8000/chat -H 'Content-Type: application/json' \
  -d '{"session_id":"demo","message":"我叫张三。"}'

curl -i -X POST http://127.0.0.1:8000/chat -H 'Content-Type: application/json' \
  -d '{"session_id":"demo","message":"我叫什么名字？只回答姓名。"}'
```

把最后一个请求的 `message` 改成空字符串再发送一次，观察状态码从 200 变成 422（如下实例），以及响应体从 `reply` 变成 `detail`。这两次响应分别对应正常处理和请求校验两条路径。

```shell
HTTP/1.1 422 Unprocessable Content
date: Tue, 01 Dec 2026 16:10:44 GMT
server: uvicorn
content-length: 147
content-type: application/json

{"detail":[{"type":"string_too_short","loc":["body","message"],"msg":"String should have at least 1 character","input":"","ctx":{"min_length":1}}]}%  
```
