# Unit 2：OpenAI 兼容 LLM 客户端

> **状态**：已实现  
> **核心代码**：`tui_agent/llm.py`  
> **配套文件**：`tests/test_llm.py`、`examples/chat_once.py`

## 1. 模块职责

Unit 2 封装面向 OpenAI 兼容 Chat Completions API 的最小同步 HTTP 客户端，负责：
- 发送前校验消息格式；
- 构造标准 `POST {BASE_URL}/chat/completions` 请求与 `Bearer` 认证头；
- 将超时、网络故障及常见 HTTP 错误映射为语义明确的异常；
- 对错误详情和对象打印中的敏感密钥进行脱敏；
- 提取模型返回的文本回复。

> 注：Function Calling 相关的结构化协议扩展属于 Unit 4 设计范围，详见 [unit4-function-calling.md](./unit4-function-calling.md)。

## 2. 核心组件与异常体系

### 核心类与辅助函数

| 组件 | 职责说明 |
| --- | --- |
| `LLMClient` | 持有 `APIConfig`、`timeout` 与可选 `http_client`，提供 `endpoint` 属性与 `chat(messages)` 入口 |
| `_validate_messages(messages)` | 发请求前校验 `messages` 为非空字典序列，确保每条消息包含有效 `role` 与 `content` |
| `_post(payload)` | 发送带 `Authorization: Bearer ...` 与 `Content-Type: application/json` 的 POST 请求 |
| `_extract_error_detail(response, api_key)` | 从非 2xx 响应体提取可读错误描述，并调用 `_sanitize_text()` 脱敏 |
| `_raise_for_error_response(...)` | 将 HTTP 状态码映射为对应的异常子类 |
| `_sanitize_text(text, api_key)` | 复用 `mask_api_key()` 替换文本中可能被网关反射的原始密钥 |

### 异常层级

```mermaid
flowchart LR
    RE["RuntimeError"] --> E["LLMError (含 status_code)"]
    E --> T["LLMTimeoutError (请求超时)"]
    E --> A["LLMAuthError (HTTP 401 / 403)"]
    E --> M["LLMModelNotFoundError (HTTP 404)"]
```

## 3. 请求发送与响应处理流程

```mermaid
flowchart TD
    A["调用 client.chat(messages)"] --> B["本地校验 messages 格式"]
    B -- "非法" --> B1["立即抛出 ValueError（不发起网络请求）"]
    B -- "合法" --> C["拼接 URL：{base_url}/chat/completions"]
    C --> D["构造 JSON payload 与 Bearer 请求头并 POST"]

    D -- "httpx.TimeoutException" --> E1["抛出 LLMTimeoutError"]
    D -- "httpx.RequestError" --> E2["脱敏错误文本后抛出 LLMError"]
    D -- "收到 HTTP Response" --> F{"response.is_success ?"}

    F -- "否 (401/403)" --> G1["提取并脱敏详情 -> 抛出 LLMAuthError"]
    F -- "否 (404)" --> G2["提取并脱敏详情 -> 抛出 LLMModelNotFoundError"]
    F -- "否 (429 / 5xx / 其他)" --> G3["提取并脱敏详情 -> 抛出 LLMError"]

    F -- "是 (2xx)" --> H["解析 JSON 并校验 choices[0].message.content"]
    H -- "JSON 非法或字段缺失" --> H1["抛出异常提示响应格式错误"]
    H -- "有效文本" --> I["返回回复字符串 str"]
```

## 4. 关键设计决策

1. **直接基于 `httpx` 实现，不引入重量级 SDK**  
   直接面向 OpenAI 兼容 HTTP 协议，便于清晰观察请求体、响应体和错误状态码，且兼容 DeepSeek、Ollama、各类兼容网关。
2. **依赖注入 `http_client` 实现完全离线测试**  
   构造函数接受可选 `http_client: httpx.Client | None`：
   - 生产环境未注入时，每次请求使用 `with httpx.Client(timeout=self.timeout)` 确保及时释放连接；
   - 测试环境注入带 `httpx.MockTransport` 的客户端，无需真实网络也不消耗 API 额度。
3. **纵深防密钥泄露**  
   - `LLMClient.__repr__()` 复用 `APIConfig.__repr__()`，避免打印客户端对象暴露密钥；
   - 网络异常和服务端错误详情均经过 `_sanitize_text()` 过滤，防止部分兼容网关把错误密钥原样回显到日志或终端。
4. **前置本地参数校验**  
   对 `timeout <= 0` 与非法 `messages` 在发起 HTTP 请求前即失败（`ValueError`），缩短排错路径。

## 5. 测试覆盖要点

`tests/test_llm.py` 基于 `httpx.MockTransport` 离线验证：
- 标准请求方法、URL 拼接（含多余末尾斜杠处理）、请求头、请求体与回复提取；
- 超时、连接异常、401/403、404、429、500 等错误映射与 `status_code` 记录；
- 异常信息与 `repr(client)` 的密钥脱敏验证；
- 非法 JSON、缺少 `choices` / `message` / `content` 响应的处理；
- 非法 `messages` 在发起网络请求前被拦截。
