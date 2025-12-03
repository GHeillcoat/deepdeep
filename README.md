# DeepSeek API 客户端与 OpenAI 兼容接口

⚠️ **重要声明**：本项目通过逆向工程分析 DeepSeek 官网 API 实现，可能随时失效。使用本项目可能违反 DeepSeek 的服务条款，存在账号被封禁的风险。本项目仅作学习研究用途，请勿用于商业用途或任何违反法律法规的场景。使用本项目所产生的一切后果由使用者自行承担。


## 项目结构

- `deepseek_api.py` - DeepSeek API 客户端实现
- `pow_solver.py` - 工作量证明（PoW）求解器，使用 WASM 模块进行高效计算
- `fastapi_server.py` - FastAPI 服务器，将 DeepSeek API 转换为 OpenAI 兼容格式
- `test.py` - 交互式测试脚本
- `.env` - 环境变量配置文件（需要手动配置）
- `wasm/` - 包含用于 PoW 计算的 WebAssembly 模块

## 功能特性

- 🤖 支持 DeepSeek 聊天 API 的完整功能
- 🔧 自动处理工作量证明（PoW）挑战
- 🔄 提供 OpenAI API 兼容的接口
- 💬 支持思考过程和搜索结果
- 📊 包含 token 使用统计
- 🌐 支持流式和非流式响应

## 缺陷
- ❌ 无法使用任何工具调用功能
- ❌ 可能存在不稳定性，取决于 DeepSeek API 的变更

## 安装依赖

```bash
pip install -r requirements.txt
```

主要依赖包括：
- `fastapi` - Web 框架
- `uvicorn` - ASGI 服务器
- `curl_cffi` - HTTP 客户端
- `wasmtime` - WebAssembly 运行时
- `numpy` - 数值计算
- `python-dotenv` - 环境变量管理
- `pydantic` - 数据验证

## 配置

1. 复制 `.env` 文件并填入DeepSeek官网抓包获取：
   ```
   DEEPSEEK_AUTH_TOKEN="your_auth_token_here"
   DEEPSEEK_COOKIE="your_cookie_here"
   ```

2. 确保 `wasm/sha3_wasm_bg.7b9ca65ddd.wasm` 文件存在于项目目录中。

## 使用方法

### 1. 启动 FastAPI 服务器

```bash
python fastapi_server.py
```

服务器将在 `http://localhost:8000` 启动，提供以下端点：

- `GET /v1/models` - 获取可用模型列表
- `POST /v1/chat/completions` - 聊天完成接口（兼容 OpenAI 格式）

### 2. 使用交互式测试脚本

```bash
python test.py
```

这将启动一个交互式命令行界面，你可以直接与 DeepSeek API 进行对话。

### 3. 作为 Python 模块使用

```python
from deepseek_api import DeepSeekClient
from pow_solver import DeepSeekPOW

# 初始化客户端
client = DeepSeekClient(auth_token="your_token", cookie="your_cookie")
pow_solver = DeepSeekPOW()

# 创建会话
session = client.create_chat_session()

# 获取并解决 PoW 挑战
challenge = client.get_pow_challenge()
pow_response = pow_solver.solve_challenge(challenge['data']['biz_data']['challenge'])

# 发送聊天请求
chat_data = {
    "chat_session_id": session['data']['biz_data']['id'],
    "parent_message_id": None,
    "prompt": "你好，请介绍一下自己",
    "ref_file_ids": [],
    "thinking_enabled": True,
    "search_enabled": True,
    "client_stream_id": "20231201-abcdef1234567890"
}

for line in client.chat_completion(data=chat_data, pow_response=pow_response):
    print(line)
```

## API 端点说明

### 聊天完成接口

请求格式完全兼容 OpenAI API：

```json
{
  "model": "deepseek-chat",
  "messages": [
    {"role": "user", "content": "你好"}
  ],
  "stream": true
}
```

支持的模型：
- `deepseek-chat` - 标准聊天模型
- `deepseek-reasoner` - 带思考过程的推理模型

## 特殊功能

### 思考过程

当使用 `deepseek-reasoner` 模型时，API 会返回模型的思考过程，以 OpenAI 的 `tool_calls` 格式封装：

```json
{
  "role": "assistant",
  "tool_calls": [
    {
      "id": "call_abcdef123456",
      "type": "function",
      "function": {
        "name": "thinking_process",
        "arguments": "这里是模型的思考内容..."
      }
    }
  ]
}
```

### 搜索结果

当启用搜索功能时，搜索结果也会通过 `tool_calls` 返回：

```json
{
  "role": "assistant",
  "tool_calls": [
    {
      "id": "call_search123456",
      "type": "function",
      "function": {
        "name": "search_results",
        "arguments": "[搜索结果的JSON数组]"
      }
    }
  ]
}
```

## 注意事项

- ⚠️ **法律风险**：本项目通过逆向工程实现，可能违反 DeepSeek 服务条款
- ⚠️ **账号风险**：使用本项目可能导致 DeepSeek 账号被封禁
- ⚠️ **稳定性**：API 接口可能随时变更，导致本项目失效
- 本项目仅用于学习和研究目的，请勿用于生产环境
- 请遵守相关法律法规和平台使用条款
- 确保 WASM 文件路径正确，否则 PoW 求解将失败
- 认证信息需要定期更新，特别是 Cookie 可能会过期

## 许可证与免责声明

本项目仅供学习和研究使用。作者不对使用本项目产生的任何后果承担责任。

**使用本项目的风险完全由使用者自行承担**，包括但不限于：
- DeepSeek 账号被封禁
- 违反平台服务条款
- 任何法律纠纷

请在使用前充分了解相关风险，并遵守当地法律法规。

## 故障排除
