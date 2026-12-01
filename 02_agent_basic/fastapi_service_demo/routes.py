"""
HTTP 接口层：将 HTTP 方法和路径映射到处理函数（路由功能）
    - 解决的问题：客户端如何请求，结果如何返回？
"""

from fastapi import APIRouter, HTTPException, Request

from .chat_service import ChatServiceError
from .schemas import ChatRequest, ChatResponse, WelcomeRequest, WelcomeResponse

router = APIRouter()


@router.post("/chat", response_model=ChatResponse)
async def chat(body: ChatRequest, request: Request) -> ChatResponse:
    """Submit a user message to an existing or new chat session.

    Args:
        body: Validated request body containing the session ID and user message.
        request: HTTP request providing access to the application's chat service.

    Returns:
        A ChatResponse containing the session ID and the assistant's reply.

    Raises:
        HTTPException: With status 502 if the chat service cannot obtain a reply.
    """
    # body 是校验后的 JSON；request.app 指向正在处理请求的 FastAPI 实例。
    service = request.app.state.chat_service
    try:
        reply = await service.generate_reply(body.session_id, body.message)
    except ChatServiceError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    return ChatResponse(session_id=body.session_id, reply=reply)


@router.post("/welcome", response_model=WelcomeResponse)
async def welcome(body: WelcomeRequest) -> WelcomeResponse:
    """Format a welcome message using the supplied name.

    Args:
        body: Validated request body containing the user's name.

    Returns:
        A WelcomeResponse containing the personalized greeting.
    """
    return WelcomeResponse(reply=f"您好，{body.name}！欢迎使用智能客服。")
