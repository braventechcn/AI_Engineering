"""创建应用，注册路由，在启动时准备共享的对话服务"""

from contextlib import asynccontextmanager

from fastapi import FastAPI

from .chat_chain import build_chat_chain
from .chat_service import ChatService
from .routes import router


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Create the shared chat service before the application accepts requests.

    Args:
        app: FastAPI application whose state will hold the chat service.

    Returns:
        An asynchronous context manager used by FastAPI at startup and shutdown.

    Yields:
        None. FastAPI serves requests between entering and exiting the context.
    """
    # yield 之前是启动阶段：每个服务进程创建一次链和会话存储
    
    # chain = build_chat_chain()        # 创建链，定义一段回复怎样生成
    # service = ChatService(chain)      # 把链交给会话服务
    # app.state.chat_service = service  # 保存实例，供这个进程后续的请求复用
    
    app.state.chat_service = ChatService(build_chat_chain())
    
    yield


app = FastAPI(title="客服对话服务", lifespan=lifespan)
app.include_router(router)
