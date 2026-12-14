# Unit 9：上下文管理与自动压缩

> **状态**：已实现  
> **核心代码**：`tui_agent/context.py`、`tui_agent/conversation.py`、`tui_agent/agent.py`、`tui_agent/tui.py`  
> **配套测试**：`tests/test_context.py`、`tests/test_tui.py`

## 1. 模块职责

Unit 9 解决长对话场景下 `messages` 不断增长导致的 token 消耗膨胀与上下文窗口溢出问题，提供模型无关的 token 估算、滑动窗口 + 摘要折叠，以及自动与手动（`/compact`）两种触发方式。

| 组件 | 所在模块 | 职责说明 |
| --- | --- | --- |
| `estimate_text_tokens` / `estimate_messages_tokens` | `tui_agent/context.py` | 零依赖中英文混合 token 估算器（CJK 约 1 token/字，非 CJK 约 4 字符/token，叠加消息开销与 `tool_calls` 序列化长度） |
| `CompressionResult` | `tui_agent/context.py` | 压缩结果对象：是否触发、压缩轮数、压缩前后估算 token 数、是否启用本地降级摘要 |
| `ContextCompressor` | `tui_agent/context.py` | 阈值判定（默认 `max_tokens=6000`、`keep_recent_turns=3`）、调用 LLM 折叠旧对话、失败时自动降级到本地截断摘要 |
| `Conversation.apply_compression()` | `tui_agent/conversation.py` | 原子保存 `_summary` 并裁剪早期轮次，将摘要与 `system_prompt` 合并为唯一一条 `system` 消息 |
| `/context` & `/compact` | `tui_agent/tui.py` | 查看当前上下文统计与手动触发压缩；CLI 支持 `--max-context-tokens` 参数 |

## 2. 上下文压缩执行流程

```mermaid
flowchart TD
    A["Agent.run(user_input) 自动触发 或 用户输入 /compact"] --> B["估算当前上下文 token 数"]
    B --> C{"满足压缩条件？（turn_count > keep_recent_turns 且超阈值/手动）"}
    C -- "否" --> Z["保持原上下文继续对话"]
    C -- "是" --> D["拆分历史：older_turns（早期轮次） + recent_turns（保留最近 N 轮）"]
    D --> E["合并已有 summary 与 older_turns，调用 client.chat() 生成要点摘要"]
    E -- "LLM 正常返回" --> F["conversation.apply_compression(summary, keep_recent_turns)"]
    E -- "LLMError（失败兜底）" --> E1["_fallback_summarize() 生成本地确定性截断摘要"] --> F
    F --> G["摘要并入唯一 system 消息，触发 on_context_compressed 通知 TUI 展示 token 变化"] --> Z
```

## 3. 关键设计决策

1. **单 `system` 消息合并策略**  
   `Conversation._build_system_content()` 将 `system_prompt` 与 `[Earlier Conversation Summary]` 拼入唯一一条 `role="system"` 消息，兼容只接受单条系统消息的 OpenAI 兼容模型与网关。
2. **滑动窗口保护近期对话**  
   始终原样保留最近 `keep_recent_turns`（默认 3 轮）对话，避免刚讨论过的细节被过度概括。
3. **降级兜底保证可用性**  
   若摘要请求因网络抖动或限流失败，`ContextCompressor` 自动切换至本地确定性摘要 `_fallback_summarize()` 并在界面注明 `(fallback summary)`，不中断主对话流程。
4. **`/clear` 同步重置摘要**  
   清空对话时同时清除 `_history` 和 `_summary`，仅保留 `system_prompt`，避免旧话题摘要残留到新会话中。
