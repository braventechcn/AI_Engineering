"""HTTP 接口的请求体和响应体。"""

from pydantic import BaseModel, ConfigDict, Field


class ChatRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    session_id: str = Field(min_length=1, max_length=100, description="同一段对话使用相同编号")
    message: str = Field(min_length=1, max_length=4000, description="用户本轮发送的消息")


class ChatResponse(BaseModel):
    session_id: str
    reply: str


class WelcomeRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    name: str = Field(min_length=1, max_length=100)


class WelcomeResponse(BaseModel):
    reply: str
