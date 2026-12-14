# Unit 5：工作区隔离、只读工具与 TUI 集成

> **状态**：已实现（Unit 5.1 工作区隔离与只读工具 + Unit 5.2 Agent 接入 Rich TUI）  
> **核心代码**：`tui_agent/workspace.py`、`tui_agent/readonly_tools.py`、`tui_agent/tui.py`  
> **配套测试**：`tests/test_workspace.py`、`tests/test_readonly_tools.py`、`tests/test_tui.py`

## 1. 模块职责

Unit 5 将底层的工具循环变成真正可用的代码阅读 Agent，分为两个清晰层次：

| 模块 | 核心对象 | 职责说明 |
| --- | --- | --- |
| `tui_agent/workspace.py` | `Workspace`、`WorkspaceError` | 统一路径安全边界：规范化路径、防目录穿越与符号链接逃逸、保护敏感路径、过滤噪声目录 |
| `tui_agent/readonly_tools.py` | `list_workspace_files`、`read_workspace_file`、`register_readonly_tools` | 注册 `list_files`、`read_file` 两个只读工具（`PermissionLevel.READ_ONLY`），带深度、条目、文件体积、行数和字符数多重上限 |
| `tui_agent/tui.py` | `ChatTUI`、`main()` | 通过 `Agent` 回调（`on_tool_call`、`on_tool_result`）透明渲染每一步工具调用，新增 `/tools` 命令与 `--workspace` / `--max-tool-rounds` CLI 参数 |

## 2. 工作区路径安全防线

```mermaid
flowchart TD
    A["用户/模型传入路径 user_path"] --> B["拒绝空路径与空字节 \\x00"]
    B --> C["Path.resolve() 展开全部 '..' 与符号链接"]
    C --> D{"candidate.is_relative_to(workspace.root) ?"}
    D -- "否（越界 / 前缀碰撞 / 符号链接逃逸）" --> E1["抛出 WorkspaceError（不泄露宿主机绝对路径）"]
    D -- "是" --> F{"is_sensitive(resolved_path) ?"}
    F -- "是（.env* / *.key / *.pem / config.local.json / .git/*）" --> E2["抛出 WorkspaceError（拒绝读取或写入）"]
    F -- "否（允许 .env.example 与普通源码）" --> G["检查目标存在性与文件/目录类型"]
    G --> H["返回安全的规范化 Path"]
```

## 3. TUI 透明观测与工具交互流程

```mermaid
sequenceDiagram
    actor User as 用户
    participant TUI as ChatTUI
    participant Agent as Agent
    participant Reg as ToolRegistry
    participant WS as Workspace

    User->>TUI: 提问（如：分析 agent.py）
    TUI->>Agent: run(user_input)（启动 Thinking... 动画）
    Agent->>TUI: on_tool_call(ToolCall)
    TUI-->>User: 渲染青色 Tool Call 面板（工具名 + 参数）
    Agent->>Reg: execute(ToolCall)
    Reg->>WS: resolve_readable_file(path)
    WS-->>Reg: 安全路径 / WorkspaceError
    Reg-->>Agent: ToolResult
    Agent->>TUI: on_tool_result(ToolResult)
    TUI-->>User: 渲染 Tool Result 摘要面板（200 字符截断，OK 灰 / Error 黄）
    Agent-->>TUI: 返回最终回复
    TUI-->>User: 渲染绿色 Markdown Assistant 面板
```

## 4. 关键设计决策

1. **`is_relative_to()` 替代字符串前缀比较**  
   避免 `/work/app-evil` 绕过 `/work/app` 前缀检查；结合 `Path.resolve()` 同时防御 `../` 路径穿越与指向工作区外的符号链接（以及工作区内指向 `.env` 的内部符号链接）。
2. **目录列举防符号链接成环**  
   `list_workspace_files()` 跳过 `.git`、`.venv`、`__pycache__`、`*.egg-info` 等噪声目录，且不递归符号链接目录，防止目录环引发死循环。
3. **只读工具内置体积与分页上限**  
   `list_files` 限制深度 `1..5`、最多 `200` 条；`read_file` 拒绝 `> 256 KB`、二进制与非 UTF-8 文件，单次最多 `200` 行 / `20000` 字符，并返回 `total_lines` 与 `truncated` 便于模型分段续读。
4. **回调解耦 UI 与业务**  
   `Agent` 仅触发 `on_tool_call` / `on_tool_result` 回调，不引入 Rich 依赖；TUI 用精简摘要展示工具结果，完整结果仍回传给模型参与推理。
