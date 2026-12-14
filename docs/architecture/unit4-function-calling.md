# Unit 4：Function Calling、Tool Registry 与 Agent Loop

> **状态**：已实现（包含 Unit 4.1 协议层、Unit 4.2 工具注册表、Unit 4.3 多轮循环）  
> **核心代码**：`tui_agent/llm.py`、`tui_agent/tools.py`、`tui_agent/agent.py`  
> **配套测试**：`tests/test_llm.py`、`tests/test_tools.py`、`tests/test_agent.py`

## 1. 分层架构概览

Unit 4 按单一功能原则拆分为三层，自底向上构成完整的工具调用闭环：

| 子阶段 | 模块 | 核心组件 | 职责 |
| --- | --- | --- | --- |
| **Unit 4.1** | `tui_agent/llm.py` | `ToolCall`、`LLMResponse`、`LLMResponseError`、`LLMClient.complete()` | OpenAI Function Calling 协议请求构造与响应解析，保留 `chat() -> str` 向后兼容 |
| **Unit 4.2** | `tui_agent/tools.py` | `ToolDefinition`、`ToolResult`、`ToolRegistry`、`ToolRegistrationError` | 白名单工具注册、OpenAI `tools` Schema 导出、`jsonschema` + `inspect` 双重校验与异常隔离执行 |
| **Unit 4.3** | `tui_agent/agent.py` | `Agent`、`AgentError`、`AgentMaxIterationsError` | 串联 `LLMClient`、`ToolRegistry` 与 `Conversation` 的多轮工具调用主循环 |

## 2. 核心数据结构

### 2.1 协议层对象（`tui_agent/llm.py`）
- `ToolCall(id, name, arguments: dict[str, Any])`：解析 `function.arguments` JSON 字符串并校验顶层必须是 JSON Object。
- `LLMResponse(content, tool_calls: tuple[ToolCall, ...], finish_reason)`：提供 `has_tool_calls` 属性区分普通回复与工具请求。
- `LLMResponseError(LLMError)`：响应 JSON 非法、缺少必要字段或 `arguments` 格式错误时抛出。

### 2.2 工具层对象（`tui_agent/tools.py`）
- `ToolDefinition(name, description, parameters, func, permission, preview_func)`：深拷贝保存 JSON Schema，通过 `to_openai_tool()` 导出。
- `ToolResult(tool_call_id, tool_name, success, output, error)`：统一封装成功结果或错误状态；`format_content()` 输出 JSON 字符串，`to_message()` 输出标准 `role="tool"` 消息字典。

### 2.3 Agent 循环控制器（`tui_agent/agent.py`）
- `Agent(client, registry, conversation, max_tool_rounds=5, *, compressor=None, on_tool_call=None, on_tool_result=None, on_context_compressed=None)`。

## 3. 完整 Agent Loop 执行流程

```mermaid
flowchart TD
    A["agent.run(user_input)"] --> B["可选：ContextCompressor.maybe_compress() 检查压缩"]
    B --> C["messages = conversation.to_messages(pending_user_input=user_input)"]
    C --> D["tools = registry.get_definitions(), tool_rounds = 0"]
    D --> E["response = client.complete(messages, tools=tools)"]

    E -- "LLMError 等异常" --> E1["直接抛出（不调用 add_turn，Conversation 不被污染）"]
    E -- "返回 LLMResponse" --> F{"response.has_tool_calls ?"}

    F -- "否（最终文本）" --> G["conversation.add_turn(user_input, response.content)"]
    G --> H["返回最终文本 response.content"]

    F -- "是（含 1 个或多个 tool_calls）" --> I{"tool_rounds >= max_tool_rounds ?"}
    I -- "是" --> I1["抛出 AgentMaxIterationsError（不执行超限批次，不写历史）"]
    I -- "否" --> J["将 assistant(tool_calls) 序列化为 OpenAI 格式并追加到临时 messages"]
    J --> K["遍历 tool_calls：触发 on_tool_call -> registry.execute() -> 触发 on_tool_result"]
    K --> L["将全部 result.to_message()（含成功或失败信息）追加到临时 messages"]
    L --> M["tool_rounds += 1"] --> E
```

## 4. 关键设计决策

1. **空 `tools=[]` 不写入请求体**  
   `LLMClient._validate_tools([])` 返回 `None`，避免部分严格 OpenAI 兼容网关拒绝空的 `"tools": []`。
2. **`jsonschema` + `inspect.signature.bind()` 双重参数防线**  
   注册期用 `Draft7Validator.check_schema()` 校验 Schema 本身；执行期先用 `jsonschema` 校验必填项与严格类型（正确区分 `bool` 与 `int`），再用 `inspect.signature.bind()` 兜底拦截多余关键字参数，确保非法调用绝不执行目标函数。
3. **注册抛异常，执行返回 `ToolResult(success=False)`**  
   注册阶段是开发者配置错误，应 fail-fast；运行阶段模型可能幻觉出未知工具或非法参数，将其封装为错误结果交还模型，使模型能够自纠并继续完成任务。
4. **临时工具历史与持久化历史分离**  
   中间的 `assistant(tool_calls)` 和 `role="tool"` 消息仅存于 `Agent.run()` 局部变量中；仅拿到最终文本回复后才调用 `conversation.add_turn(user_input, reply)`，既保持 `Conversation` 结构简洁，又保证失败时零污染。
