import json
import logging
import os
import time
from typing import Dict, Iterator, List, Optional

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from deepseek_api import DeepSeekClient
from pow_solver import DeepSeekPOW

load_dotenv()

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)

app = FastAPI(
    title="DeepSeek to OpenAI API Adapter",
    description="将 DeepSeek API 转换为兼容 OpenAI 的格式，并包含思考、搜索及用量统计。",
)


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str
    messages: List[ChatMessage]
    stream: bool = False
    # 防止某些客户端报错，保留但不使用以下参数
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None
    top_p: Optional[float] = None
    stop: Optional[List[str]] = None


class ModelData(BaseModel):
    id: str
    object: str = "model"
    created: float = Field(default_factory=time.time)
    owned_by: str = "deepseek"


class ModelList(BaseModel):
    object: str = "list"
    data: List[ModelData]


class DeltaFunctionCall(BaseModel):
    name: Optional[str] = None
    arguments: Optional[str] = None


class DeltaToolCall(BaseModel):
    index: int
    id: Optional[str] = None
    type: str = "function"
    function: DeltaFunctionCall


class DeltaMessage(BaseModel):
    role: Optional[str] = None
    content: Optional[str] = None
    tool_calls: Optional[List[DeltaToolCall]] = None


class ChatCompletionResponseChoice(BaseModel):
    index: int
    delta: DeltaMessage
    finish_reason: Optional[str] = None


class Usage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class ChatCompletionStreamingResponse(BaseModel):
    id: str = "chatcmpl-deepseek"
    object: str = "chat.completion.chunk"
    created: float = Field(default_factory=time.time)
    model: str
    choices: List[ChatCompletionResponseChoice]
    usage: Optional[Usage] = None


auth_token = os.getenv("DEEPSEEK_AUTH_TOKEN")
cookie = os.getenv("DEEPSEEK_COOKIE")

if not auth_token or not cookie:
    raise ValueError("请在 .env 文件中设置 DEEPSEEK_AUTH_TOKEN 和 DEEPSEEK_COOKIE")

client = DeepSeekClient(auth_token=auth_token, cookie=cookie)
pow_solver = DeepSeekPOW()


@app.get("/v1/models", response_model=ModelList)
async def get_models():
    """返回兼容 OpenAI 的模型列表。"""
    return ModelList(
        data=[
            ModelData(id="deepseek-chat"),
            ModelData(id="deepseek-reasoner"),
        ]
    )


async def stream_openai_response(deepseek_stream: Iterator[str], model: str):
    """
    将 DeepSeek 的流式响应精细地转换为 OpenAI 格式的流，
    使用 tool_calls 来封装搜索和思考过程，并使用状态机正确处理连续的文本增量及用量。
    """
    yield f"data: {ChatCompletionStreamingResponse(model=model, choices=[ChatCompletionResponseChoice(index=0, delta=DeltaMessage(role='assistant'))]).model_dump_json(exclude_none=True)}\n\n"

    current_stream_target = None
    thinking_tool_id = f"call_{os.urandom(8).hex()}"
    thinking_started = False
    accumulated_token_usage = -1

    for line in deepseek_stream:
        if not line.startswith("data:"):
            continue

        try:
            data_str = line[len("data: ") :].strip()
            if not data_str:
                continue
            data = json.loads(data_str)

            path = data.get("p")
            op = data.get("o")

            if path == "response" and op == "BATCH" and isinstance(data.get("v"), list):
                for item in data["v"]:
                    if item.get("p") == "accumulated_token_usage" and isinstance(
                        item.get("v"), int
                    ):
                        accumulated_token_usage = item["v"]
                        logging.info(f"捕获到 token 用量: {accumulated_token_usage}")
                        break

            if path:
                if path == "response/content":
                    current_stream_target = "content"
                elif path == "response/thinking_content":
                    current_stream_target = "thinking"
                elif path == "response/search_results":
                    current_stream_target = "search"
                else:
                    current_stream_target = None

            value = data.get("v")
            if not value:
                continue

            if current_stream_target == "content" and isinstance(value, str):
                chunk = ChatCompletionStreamingResponse(
                    model=model,
                    choices=[
                        ChatCompletionResponseChoice(
                            index=0, delta=DeltaMessage(content=value)
                        )
                    ],
                )
                yield f"data: {chunk.model_dump_json(exclude_none=True)}\n\n"

            elif current_stream_target == "thinking" and isinstance(value, str):
                if not thinking_started:
                    thinking_started = True
                    start_tool_chunk = ChatCompletionStreamingResponse(
                        model=model,
                        choices=[
                            ChatCompletionResponseChoice(
                                index=0,
                                delta=DeltaMessage(
                                    tool_calls=[
                                        DeltaToolCall(
                                            index=1,
                                            id=thinking_tool_id,
                                            function=DeltaFunctionCall(
                                                name="thinking_process", arguments=""
                                            ),
                                        )
                                    ]
                                ),
                            )
                        ],
                    )
                    yield f"data: {start_tool_chunk.model_dump_json(exclude_none=True)}\n\n"

                args_delta_chunk = ChatCompletionStreamingResponse(
                    model=model,
                    choices=[
                        ChatCompletionResponseChoice(
                            index=0,
                            delta=DeltaMessage(
                                tool_calls=[
                                    DeltaToolCall(
                                        index=1,
                                        function=DeltaFunctionCall(arguments=value),
                                    )
                                ]
                            ),
                        )
                    ],
                )
                yield f"data: {args_delta_chunk.model_dump_json(exclude_none=True)}\n\n"

            elif (
                current_stream_target == "search"
                and path == "response/search_results"
                and isinstance(value, list)
            ):
                search_tool_id = f"call_{os.urandom(8).hex()}"
                tool_call_chunk = ChatCompletionStreamingResponse(
                    model=model,
                    choices=[
                        ChatCompletionResponseChoice(
                            index=0,
                            delta=DeltaMessage(
                                tool_calls=[
                                    DeltaToolCall(
                                        index=0,
                                        id=search_tool_id,
                                        function=DeltaFunctionCall(
                                            name="search_results",
                                            arguments=json.dumps(
                                                value, ensure_ascii=False
                                            ),
                                        ),
                                    )
                                ]
                            ),
                        )
                    ],
                )
                yield f"data: {tool_call_chunk.model_dump_json(exclude_none=True)}\n\n"

        except json.JSONDecodeError:
            logging.warning(f"无法解析的 JSON 数据行: {line}")
            continue

    final_usage = None
    if accumulated_token_usage != -1:
        final_usage = Usage(
            prompt_tokens=-1,
            completion_tokens=accumulated_token_usage,
            total_tokens=accumulated_token_usage,
        )

    final_chunk = ChatCompletionStreamingResponse(
        model=model,
        choices=[
            ChatCompletionResponseChoice(
                index=0, delta=DeltaMessage(), finish_reason="stop"
            )
        ],
        usage=final_usage,
    )
    yield f"data: {final_chunk.model_dump_json(exclude_none=True)}\n\n"
    yield "data: [DONE]\n\n"
    logging.info("OpenAI 格式的流式响应结束。")


@app.post("/v1/chat/completions")
async def chat_completions(request: ChatCompletionRequest):
    user_prompt = request.messages[-1].content if request.messages else ""

    if request.model == "deepseek-reasoner":
        thinking_enabled = True
    else:
        thinking_enabled = False

    search_enabled = True

    try:
        session_response = client.create_chat_session()
        chat_session_id = session_response.get("data", {}).get("biz_data", {}).get("id")
        if not chat_session_id:
            raise Exception("无法创建聊天会话。")

        challenge_response = client.get_pow_challenge()
        challenge_config = challenge_response["data"]["biz_data"]["challenge"]
        challenge_config["target_path"] = "/api/v0/chat/completion"
        x_ds_pow_response = pow_solver.solve_challenge(challenge_config)
    except Exception as e:
        logging.error(f"准备请求时失败: {e}")
        return {"error": str(e)}

    deepseek_payload = {
        "chat_session_id": chat_session_id,
        "parent_message_id": None,
        "prompt": user_prompt,
        "ref_file_ids": [],
        "thinking_enabled": thinking_enabled,
        "search_enabled": search_enabled,
        "client_stream_id": f"{time.strftime('%Y%m%d')}-{os.urandom(8).hex()}",
    }

    deepseek_stream = client.chat_completion(
        data=deepseek_payload, pow_response=x_ds_pow_response
    )

    if request.stream:
        return StreamingResponse(
            stream_openai_response(deepseek_stream, request.model),
            media_type="text/event-stream",
        )
    else:
        full_content = ""
        accumulated_token_usage = -1
        for line in deepseek_stream:
            if line.startswith("data:"):
                try:
                    data_str = line[len("data: ") :].strip()
                    if not data_str:
                        continue
                    data = json.loads(data_str)

                    path = data.get("p")
                    op = data.get("o")
                    value = data.get("v")

                    if (
                        path == "response/content"
                        and op == "APPEND"
                        and isinstance(value, str)
                    ):
                        full_content += value

                    if path == "response" and op == "BATCH" and isinstance(value, list):
                        for item in value:
                            if item.get(
                                "p"
                            ) == "accumulated_token_usage" and isinstance(
                                item.get("v"), int
                            ):
                                accumulated_token_usage = item["v"]
                                break
                except json.JSONDecodeError:
                    continue

        final_usage = (
            Usage(
                prompt_tokens=-1,
                completion_tokens=accumulated_token_usage,
                total_tokens=accumulated_token_usage,
            )
            if accumulated_token_usage != -1
            else None
        )

        return {
            "id": "chatcmpl-deepseek-nonstream",
            "object": "chat.completion",
            "created": time.time(),
            "model": request.model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": full_content},
                    "finish_reason": "stop",
                }
            ],
            "usage": final_usage,
        }


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
