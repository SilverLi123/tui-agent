# Unit 4：Function Calling 协议支持（设计方案）

> **状态**：待开发（设计方案）  
> **说明**：本文档整理自 Unit 4.1 的架构设计方案，用于学习与评审参考，**尚未作为已完成功能发布**。  
> **规划涉及文件**：`tui_agent/llm.py`、`tui_agent/__init__.py`、`tests/test_llm.py`

## 1. 设计目标与阶段边界

Unit 4 的长期目标是实现「Agent Loop 与 Function Calling」，按单一功能原则拆分为多个子阶段推进。**Unit 4.1 仅聚焦协议层**：让 `LLMClient` 能够理解 OpenAI Chat Completions API 的 Function Calling 请求与响应格式。

### 本阶段目标（规划中）
- 支持在 Chat Completions 请求体中传入 OpenAI 规范的 `tools` 参数；
- 返回结构化响应对象，同时支持普通文本回复与 `tool_calls`；
- 解析单个及多个工具调用的 `id`、`name` 与反序列化后的 `arguments`（`dict`）；
- 正确处理工具调用场景下 `content` 为 `null` 或与 `tool_calls` 共存的情况；
- 对无效 `arguments` JSON 或缺失必要字段的工具调用响应抛出明确异常；
- 保留现有 `LLMClient.chat() -> str` 接口，保持与 Unit 3 完全兼容。

### 明确不纳入本阶段的范围
- 不实现 Tool Registry（工具注册表）；
- 不执行任何具体工具（无文件读写、无终端命令执行）；
- 不实现多轮自主 Agent Loop；
- 不修改现有 Rich TUI 界面与 `Conversation` 模块。

## 2. 规划的数据结构设计

延续 `APIConfig` 的不可变风格，计划使用标准库 `@dataclass(frozen=True)` 定义协议对象：

```python
class LLMResponseError(LLMError):
    """响应体 JSON 或 tool_calls 格式非法时抛出的异常（继承自 LLMError）。"""

@dataclass(frozen=True)
class ToolCall:
    id: str                     # 工具调用唯一标识（后续回传 tool 结果时作为 tool_call_id）
    name: str                   # 模型请求调用的工具名称
    arguments: dict[str, Any]   # 由 function.arguments JSON 字符串解析得到的参数字典

@dataclass(frozen=True)
class LLMResponse:
    content: str | None = None              # 文本回复；纯工具调用时可能为 None
    tool_calls: tuple[ToolCall, ...] = ()   # 不可变工具调用元组
    finish_reason: str | None = None        # 模型结束原因（如 "stop"、"tool_calls"）

    @property
    def has_tool_calls(self) -> bool:
        return bool(self.tool_calls)
```

### 接口分层与向后兼容规划

| 方法 | 返回类型 | 规划定位 |
| --- | --- | --- |
| `LLMClient.complete(messages, *, tools=None)` | `LLMResponse` | 新增核心协议方法，支持传入 `tools` 并返回结构化响应 |
| `LLMClient.chat(messages)` | `str` | 保留既有接口，内部委托 `complete(messages)`；当 `content is None` 时抛出 `LLMResponseError` |

## 3. 规划的请求与响应处理流程

```mermaid
flowchart TD
    A["调用 client.complete(messages, tools=...)"] --> B["校验 messages（兼容含 tool_calls / tool_call_id 的协议消息）"]
    B --> C{"是否传入非空 tools ？"}
    C -- "None 或空列表 []" --> D["构造 payload：{model, messages}"]
    C -- "非空列表" --> C1["校验 tools 结构（type='function', function.name 非空）"] --> D1["构造 payload：{model, messages, tools}"]

    D --> E["POST {BASE_URL}/chat/completions"]
    D1 --> E

    E -- "超时 / 网络 / HTTP 错误" --> E1["复用既有异常映射与 API Key 脱敏逻辑"]
    E -- "HTTP 2xx" --> F["解析 JSON 并提取 choices[0].message 与 finish_reason"]

    F -- "顶层结构缺失或非法 JSON" --> F1["抛出 LLMResponseError"]
    F -- "有效 message" --> G{"message.tool_calls 是否非空？"}

    G -- "是" --> H["逐条校验 id / type=='function' / function.name / arguments(str)"]
    H --> I["json.loads(arguments) 并验证结果为 dict"]
    I -- "JSON 无效、非 dict 或缺字段" --> I1["抛出 LLMResponseError（标明工具名与索引）"]
    I -- "全部有效" --> J["返回 LLMResponse(content, tool_calls, finish_reason)"]

    G -- "否" --> K{"content 是否为 str ？"}
    K -- "是" --> J
    K -- "否（content 为 null 且无 tool_calls）" --> K1["抛出 LLMResponseError"]
```

## 4. 关键设计考量与兼容性风险

1. **避免向网关发送空 `tools: []`**  
   部分 OpenAI 兼容服务端在请求体包含空数组 `"tools": []` 时会返回 HTTP 400。因此设计上约定：当 `tools` 为 `None` 或空序列时，不向 payload 写入 `"tools"` 键。
2. **严格校验 `arguments` 必须解码为 JSON Object**  
   OpenAI 协议规定 `function.arguments` 为编码后的 JSON 字符串。设计方案要求先确认其为 `str`，再经 `json.loads()` 解析并校验顶层类型为 `dict`，防止模型生成截断 JSON 或数组/标量导致下游工具调用出现隐蔽错误。
3. **兼容网关的潜在协议差异**  
   - 少数非标准网关可能对无参函数返回空字符串 `""` 而非 `"{}"`，或省略 `tool_calls[i].type` 字段；严格校验模式会直接抛出 `LLMResponseError`，避免掩盖截断响应。
   - 本阶段仅做非流式同步解析，暂不涉及 SSE 流式分片拼接。
4. **面向后续阶段的演进路径**  
   完成 Unit 4.1 协议层后，后续将在此基础上依次演进：

```mermaid
flowchart LR
    U41["Unit 4.1（规划中）：Function Calling 协议层"] --> U42["后续：Tool Registry 与工具执行器"]
    U42 --> U43["后续：多轮 Agent Loop"]
    U43 --> U5["后续：工作区隔离与权限审批"]
```

## 5. 规划的离线测试方案

计划继续在 `tests/test_llm.py` 中基于 `httpx.MockTransport` 离线验证，不消耗真实 API 额度：
- `complete()` 普通文本响应与 `has_tool_calls is False`；
- `complete()` 携带 `tools` 的单个工具调用（`content: null`）与多个工具调用（含 `content` 并存）；
- 空 `tools=[]` 不写入请求体，非法 `tools` 在发请求前抛出 `ValueError`；
- 无效 `arguments` JSON（语法错误、空串、数组、数字、`null`）触发 `LLMResponseError`；
- 缺少 `id`、`type`、`function`、`name`、`arguments` 或 `tool_calls` 类型非法触发 `LLMResponseError`；
- `chat()` 与全部既有测试保持向后兼容。
