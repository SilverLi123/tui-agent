# Unit 7–8：文件编辑（Diff 预览）与受控命令执行

> **状态**：已实现（Unit 7 文件编辑与 Diff 预览 + Unit 8 受控终端命令执行）  
> **核心代码**：`tui_agent/write_tools.py`、`tui_agent/command_tools.py`、`tui_agent/workspace.py`、`tui_agent/tui.py`  
> **配套测试**：`tests/test_write_tools.py`、`tests/test_command_tools.py`、`tests/test_tui.py`

## 1. 敏感工具总览

Unit 7 与 Unit 8 均建立在 Unit 5（`Workspace`）与 Unit 6（`PermissionManager` + `preview_func`）之上，所有写入和命令执行工具均声明为 `PermissionLevel.SENSITIVE`：

| 工具名 | 所在模块 | 权限级别 | 审批前预览（`preview_func`） | 核心安全约束 |
| --- | --- | --- | --- | --- |
| `write_file` | `tui_agent/write_tools.py` | `sensitive` | 彩色 unified diff（新文件从 `/dev/null` 对比） | `Workspace.resolve_writable_file()` 拦截越界、逃逸符号链接、`.env`/`*.key`/`.git/*`；限制 `<= 256 KB`、拒绝空字节与二进制文件 |
| `edit_file` | `tui_agent/write_tools.py` | `sensitive` | 彩色 unified diff（红删绿增） | 仅允许编辑已有 UTF-8 文本文件；默认 `replace_all=false` 时强制 `old_text` 唯一匹配，防误改 |
| `run_command` | `tui_agent/command_tools.py` | `sensitive` | 命令文本 + 工作目录 + 超时时间 | 锁定 `cwd` 在工作区内、拦截灾难性破坏命令模式、剥离 `API_KEY` 等敏感环境变量、`stdin=DEVNULL`、超时 `1–60s`、单流输出截断 `8000` 字符 |

## 2. 文件编辑与 Diff 预览流程（Unit 7）

```mermaid
flowchart TD
    A["模型发起 write_file / edit_file"] --> B["preview_func（只读，绝不触碰磁盘）"]
    B --> C["Workspace 校验路径与敏感规则 + UTF-8/体积检查 + old_text 唯一性校验"]
    C -- "失败" --> E1["返回 ToolResult(success=False)（不审批、不写盘）"]
    C -- "成功" --> D["difflib.unified_diff 生成预览（超 120 行自动截断）"]
    D --> E["TUI 渲染 Approval Required + 彩色 Diff Preview（+ 绿 / - 红 / @@ 青）"]
    E -- "拒绝 / Ctrl+C" --> E2["磁盘零改动，返回 Permission denied"]
    E -- "输入 y 批准" --> F["写入磁盘并返回 {path, bytes_written, diff, ...}"]
```

## 3. 受控命令执行流程（Unit 8）

```mermaid
flowchart TD
    A["模型发起 run_command(command, cwd, timeout)"] --> B["preview_run_workspace_command（不启动子进程）"]
    B --> C["校验非空/无空字节 + 拦截 rm -rf /、fork bomb、mkfs、dd of=/dev 等高危模式 + Workspace.resolve_directory(cwd)"]
    C -- "拦截或越界" --> E1["返回 ToolResult(success=False)（不审批）"]
    C -- "通过" --> D["TUI 展示 Approval Required + Command / Working Directory / Timeout 预览"]
    D -- "拒绝 / Ctrl+C" --> E2["不启动子进程，返回 Permission denied"]
    D -- "输入 y 批准" --> F["subprocess.run(cwd=resolved_cwd, stdin=DEVNULL, timeout=..., env=safe_env)"]
    F -- "TimeoutExpired" --> R1["返回 {exit_code: None, timed_out: True, stdout, stderr, truncated}"]
    F -- "执行完成（0 或非零退出码）" --> R2["按 8000 字符截断 stdout/stderr，返回结构化输出供模型诊断"]
```

## 4. 关键设计决策

1. **预览与落盘严格分离**  
   文件编辑的 `preview_write_workspace_file` 与 `preview_edit_workspace_file` 只读不写，确保用户在看到 Diff 后按 `n` 或 `Ctrl+C` 时磁盘绝对无副作用。
2. **Rich Diff 安全着色**  
   `tui_agent/tui.py` 中的 `_render_diff_text()` 逐行使用 `Text.append(line, style=...)` 着色，避免代码片段里的方括号 `[...]` 被误解析为 Rich 标记。
3. **非零退出码作为有效诊断信息返回**  
   执行 `pytest` 失败返回 `exit_code=1` 时，`run_command` 仍返回 `ToolResult(success=True, output=...)` 并附带 `stdout`/`stderr`，让 Agent 可以自主分析报错并修复代码。
4. **子进程环境脱敏**  
   `_build_safe_env()` 剥离 `API_KEY`、`OPENAI_API_KEY`、`DEEPSEEK_API_KEY`、`ANTHROPIC_API_KEY`，降低命令打印环境变量泄露凭据的风险。
