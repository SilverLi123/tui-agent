# Unit 3：多轮对话管理与 Rich TUI

> **状态**：已实现  
> **核心代码**：`tui_agent/conversation.py`、`tui_agent/tui.py`、`tui_agent/__main__.py`  
> **配套文件**：`pyproject.toml`、`tests/test_conversation.py`、`tests/test_tui.py`

## 1. 模块职责与分层

Unit 3 将“对话状态管理”与“终端界面交互”分离，复用 Unit 1 的 `load_config()` 与 Unit 2 的 `LLMClient`，构建完整的可交互终端多轮对话应用。

| 模块 | 核心对象 | 职责说明 |
| --- | --- | --- |
| `tui_agent/conversation.py` | `Conversation`、`DEFAULT_SYSTEM_PROMPT` | 纯 Python 对话状态管理：维护 `system_prompt` 与多轮历史 `_history`，无 UI 与网络依赖 |
| `tui_agent/tui.py` | `ChatTUI`、`build_arg_parser()`、`main()` | Rich 界面渲染、命令分发、REPL 主循环、中断/异常处理以及 CLI 启动入口 |
| `tui_agent/__main__.py` | 模块入口 | 支持 `python -m tui_agent` 启动（同时在 `pyproject.toml` 注册 `tui-agent` 命令） |

## 2. 核心组件交互时序

```mermaid
sequenceDiagram
    actor User as 用户
    participant TUI as ChatTUI
    participant Conv as Conversation
    participant LLM as LLMClient

    User->>TUI: 输入消息（You >）
    TUI->>Conv: to_messages(pending_user_input)
    Conv-->>TUI: 返回 [system?, ...history, pending_user] 副本
    TUI->>LLM: chat(messages)（显示 Thinking... 动画）
    alt 调用成功
        LLM-->>TUI: 返回 reply 文本
        TUI->>Conv: add_turn(user_input, reply)
        TUI-->>User: 渲染绿色 Assistant Panel（Markdown）
    else LLMError 或 Ctrl+C 中断
        LLM-->>TUI: 抛出异常
        TUI-->>User: 渲染红色 Error Panel 或黄色取消提示（不修改历史）
    end
```

## 3. TUI 主循环与命令处理流程

```mermaid
flowchart TD
    A["启动：tui-agent 或 python -m tui_agent"] --> B["解析 --system 参数"]
    B --> C["load_config() 加载配置"]
    C -- "ConfigError" --> C1["渲染红色 Configuration Error Panel 并返回 1"]
    C -- "成功" --> D["创建 LLMClient、Conversation、ChatTUI"]
    D --> E["渲染蓝色欢迎 Panel（仅显示模型与 Base URL）"]
    E --> F["等待用户输入（You >）"]

    F -- "Ctrl+C (KeyboardInterrupt)" --> F1["打印取消提示并回到提示符"] --> F
    F -- "Ctrl+D (EOFError)" --> Z["打印 Goodbye! 并返回 0"]
    F -- "空输入 / 纯空白" --> F

    F -- "以 / 开头" --> G{"匹配内置命令"}
    G -- "/help" --> G1["渲染命令帮助 Table"] --> F
    G -- "/clear" --> G2["conversation.clear()（保留 system prompt）并提示清除轮数"] --> F
    G -- "/exit" --> Z
    G -- "未知命令" --> G3["提示未知命令，不发请求"] --> F

    F -- "普通对话文本" --> H["to_messages(pending_user_input) 拼装上下文"]
    H --> I["console.status('Thinking...') + client.chat(messages)"]
    I -- "KeyboardInterrupt" --> I1["提示请求已中断（不写历史）"] --> F
    I -- "LLMError" --> I2["渲染红色 Error Panel（不写历史）"] --> F
    I -- "成功" --> J["add_turn(user_input, reply)"] --> K["渲染绿色 Markdown Assistant Panel"] --> F
```

## 4. 关键设计决策

1. **事务式历史写入，避免失败污染上下文**  
   发送请求前只通过 `Conversation.to_messages(pending_user_input)` 生成临时消息列表；仅在 `LLMClient.chat()` 成功返回后才调用 `add_turn()` 成对写入 `user` 与 `assistant`。超时、鉴权失败或中途 `Ctrl+C` 都不会留下孤立的 `user` 消息。
2. **防御性拷贝保护内部状态**  
   `Conversation.to_messages()` 与 `messages` 属性每次均返回新列表与新字典副本，外部调用方无法意外篡改历史记录。
3. **`/clear` 保留 `system_prompt`**  
   清空对话仅重置 `_history` 并返回清除的轮数，保持当前会话的角色设定不变；需要禁用时可通过 `--system ""` 显式关闭。
4. **视觉区分与防 Rich 标记注入**  
   - 使用不同边框颜色与组件清晰区分欢迎信息（蓝）、用户输入（青）、模型回复（绿 + Markdown）、命令提示（黄）和错误信息（红）。
   - 错误信息与系统提示均用 `rich.text.Text(...)` 包裹，防止错误文本中的 `[401]`、`[Errno ...]` 等方括号被 Rich 误解析为样式标签。
5. **面向测试的依赖注入**  
   `ChatTUI` 支持注入内存缓冲 `Console(file=StringIO())` 与自定义 `input_func`，使整个 REPL 流程（多轮上下文、命令、`Ctrl+C`、`Ctrl+D`、异常恢复）均可完全离线自动化测试。

## 5. 测试覆盖要点

- `tests/test_conversation.py`：默认/自定义/禁用 `system_prompt`、多轮累加与 `pending_user_input` 不副作用、`clear()` 保留系统提示、防御性拷贝、非法参数校验。
- `tests/test_tui.py`：多轮历史传递与密钥防泄露、空输入与 `/help` / `/clear` / `/exit` / 未知命令、输入态与请求态 `Ctrl+C`、`Ctrl+D`、API 报错展示与历史不污染、CLI 配置错误退出码与 `--system` 参数传递。
