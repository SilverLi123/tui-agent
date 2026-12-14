# Unit 6：权限控制与人工审批系统

> **状态**：已实现  
> **核心代码**：`tui_agent/permissions.py`、`tui_agent/tools.py`、`tui_agent/tui.py`  
> **配套测试**：`tests/test_permissions.py`、`tests/test_tui.py`

## 1. 模块职责

Unit 6 在工具执行链路中建立了统一的人工确认闸门（Human-in-the-Loop），在引入写文件与命令执行工具之前先完成安全防线建设。

| 组件 | 所在模块 | 职责说明 |
| --- | --- | --- |
| `PermissionLevel` | `tui_agent/permissions.py` | 工具风险分级枚举：`READ_ONLY`（自动放行）与 `SENSITIVE`（必须人工确认） |
| `ApprovalRequest` | `tui_agent/permissions.py` | 传递给审批器的结构化上下文：工具名、参数、风险级别、说明与可选 `preview`（供 Diff/命令预览复用） |
| `ApprovalDecision` | `tui_agent/permissions.py` | 权限检查结果：`approved: bool` 与拒绝原因 `reason` |
| `PermissionManager` | `tui_agent/permissions.py` | 默认拒绝策略控制器；未配置审批器、`Ctrl+C` 或回调异常时均安全拒绝（fail-closed） |
| `ChatTUI.prompt_for_approval()` | `tui_agent/tui.py` | 暂停 `Thinking...` 动画，渲染黄色 `Approval Required` 面板并等待 `[y/N]` 确认，结束后恢复动画 |

## 2. 工具执行三道防线流程

```mermaid
flowchart TD
    A["ToolRegistry.execute(tool_call)"] --> B["防线 1：查白名单 + JSON Schema 参数校验"]
    B -- "失败" --> R0["ToolResult(success=False)（不触发预览与审批）"]
    B -- "通过" --> C["防线 2：inspect.signature.bind 绑定校验 + 可选 preview_func 预检"]
    C -- "失败" --> R1["ToolResult(success=False)（不打扰人工审批）"]
    C -- "通过" --> D["防线 3：PermissionManager.check(ApprovalRequest)"]

    D --> E{"permission == READ_ONLY ?"}
    E -- "是" --> G["执行目标 Python 函数"]
    E -- "否 (SENSITIVE)" --> F{"approval_handler 是否存在？"}
    F -- "否（默认拒绝）" --> R2["ToolResult(success=False, error='...no approval handler')"]
    F -- "是" --> H["TUI 暂停 Spinner -> 展示 Approval Required 面板 -> [y/N]"]
    H -- "输入 y / yes" --> G
    H -- "输入 n / 空回车 / Ctrl+C / 异常" --> R3["恢复 Spinner -> ToolResult(success=False, error='Permission denied...')（不执行函数）"]
```

## 3. 关键设计决策

1. **默认拒绝与 Fail-Closed**  
   `ToolRegistry()` 默认构造 `PermissionManager(approval_handler=None)`；只要工具标记为 `SENSITIVE`，在未显式接入人工审批器、用户输入非 `y/yes`、按 `Ctrl+C` 或审批回调异常时，一律拒绝执行。
2. **先校验与预检，后弹窗审批**  
   非法参数、越界路径、找不到的替换文本都在审批前被拦截，避免让用户审批一个必然失败的无效调用。
3. **审批时暂停与恢复 Rich Spinner**  
   `ChatTUI` 在等待 `[y/N]` 输入前调用 `active_status.stop()`，在 `finally` 中调用 `active_status.start()`，防止终端动态动画线程与交互输入争抢光标。
4. **拒绝结果结构化回传模型**  
   被用户拒绝的敏感操作会以 `{"ok": false, "error": "Permission denied by user..."}` 返回给 `Agent`，模型能够理解并尊重用户的拒绝决定。
