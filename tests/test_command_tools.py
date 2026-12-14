"""Offline unit tests for the controlled workspace run_command tool."""

from pathlib import Path
import sys

import pytest

from tui_agent.command_tools import register_command_tools, run_workspace_command
from tui_agent.llm import ToolCall
from tui_agent.permissions import ApprovalRequest, PermissionLevel, PermissionManager
from tui_agent.tools import ToolRegistry
from tui_agent.workspace import Workspace


def test_run_command_requires_approval_and_executes_in_workspace(tmp_path: Path) -> None:
    sub = tmp_path / "subdir"
    sub.mkdir()
    workspace = Workspace(tmp_path)
    seen_requests: list[ApprovalRequest] = []

    def approve(req: ApprovalRequest) -> bool:
        seen_requests.append(req)
        return True

    registry = ToolRegistry(permission_manager=PermissionManager(approve))
    register_command_tools(registry, workspace)

    definition = registry.get("run_command")
    assert definition is not None
    assert definition.permission == PermissionLevel.SENSITIVE

    result = registry.execute(
        ToolCall(
            id="cmd_1",
            name="run_command",
            arguments={
                "command": f"{sys.executable} -c \"import os, sys; print(os.getcwd()); print('err', file=sys.stderr)\"",
                "cwd": "subdir",
            },
        )
    )

    assert result.success is True
    assert result.output["exit_code"] == 0
    assert result.output["timed_out"] is False
    assert result.output["cwd"] == "subdir"
    assert result.output["stdout"].strip() == str(sub.resolve())
    assert result.output["stderr"].strip() == "err"
    assert result.output["truncated"] is False
    assert len(seen_requests) == 1
    assert seen_requests[0].preview is not None
    assert "Working Directory: subdir" in seen_requests[0].preview


def test_run_command_denied_or_default_deny_does_not_execute(tmp_path: Path) -> None:
    marker = tmp_path / "should_not_exist.txt"
    workspace = Workspace(tmp_path)
    cmd = f"{sys.executable} -c \"open('should_not_exist.txt', 'w').write('x')\""

    # 1. 未配置审批器：默认拒绝
    default_registry = ToolRegistry()
    register_command_tools(default_registry, workspace)
    res_default = default_registry.execute(
        ToolCall(id="cmd_def", name="run_command", arguments={"command": cmd})
    )
    assert res_default.success is False
    assert "no approval handler" in (res_default.error or "")
    assert not marker.exists()

    # 2. 用户拒绝
    deny_registry = ToolRegistry(permission_manager=PermissionManager(lambda _req: False))
    register_command_tools(deny_registry, workspace)
    res_deny = deny_registry.execute(
        ToolCall(id="cmd_deny", name="run_command", arguments={"command": cmd})
    )
    assert res_deny.success is False
    assert "Permission denied by user" in (res_deny.error or "")
    assert not marker.exists()


def test_run_command_captures_nonzero_exit_code(tmp_path: Path) -> None:
    workspace = Workspace(tmp_path)
    registry = ToolRegistry(permission_manager=PermissionManager(lambda _req: True))
    register_command_tools(registry, workspace)

    result = registry.execute(
        ToolCall(
            id="cmd_fail",
            name="run_command",
            arguments={
                "command": f"{sys.executable} -c \"import sys; print('failed test'); sys.exit(2)\""
            },
        )
    )

    # 非零退出码是正常诊断结果（如 pytest 用例失败），返回 success=True 供模型读取错误输出
    assert result.success is True
    assert result.output["exit_code"] == 2
    assert result.output["timed_out"] is False
    assert "failed test" in result.output["stdout"]


def test_run_command_enforces_timeout_and_output_truncation(tmp_path: Path) -> None:
    workspace = Workspace(tmp_path)

    timed_out = run_workspace_command(
        workspace,
        command=f"{sys.executable} -c \"import time; time.sleep(5)\"",
        timeout=1,
    )
    assert timed_out["timed_out"] is True
    assert timed_out["exit_code"] is None

    truncated = run_workspace_command(
        workspace,
        command=f"{sys.executable} -c \"print('A' * 500)\"",
        max_output_chars=50,
    )
    assert truncated["timed_out"] is False
    assert truncated["truncated"] is True
    assert "output truncated" in truncated["stdout"]


def test_run_command_strips_api_key_env_vars(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("API_KEY", "sk-super-secret-env-key")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-secret")
    workspace = Workspace(tmp_path)

    result = run_workspace_command(
        workspace,
        command=f"{sys.executable} -c \"import os; print(os.environ.get('API_KEY'), os.environ.get('OPENAI_API_KEY'))\"",
    )

    assert result["exit_code"] == 0
    assert result["stdout"].strip() == "None None"
    assert "sk-super-secret" not in result["stdout"]


@pytest.mark.parametrize(
    "bad_call",
    [
        ToolCall(id="b1", name="run_command", arguments={"command": "   "}),
        ToolCall(id="b2", name="run_command", arguments={"command": "echo hi\x00"}),
        ToolCall(id="b3", name="run_command", arguments={"command": "rm -rf /"}),
        ToolCall(id="b4", name="run_command", arguments={"command": "rm -rf /*"}),
        ToolCall(id="b5", name="run_command", arguments={"command": ":(){ :|:& };:"}),
        ToolCall(id="b6", name="run_command", arguments={"command": "dd if=/dev/zero of=/dev/sda"}),
        ToolCall(id="b7", name="run_command", arguments={"command": "echo hi", "cwd": ".."}),
        ToolCall(id="b8", name="run_command", arguments={"command": "echo hi", "cwd": ".git"}),
        ToolCall(id="b9", name="run_command", arguments={"command": "echo hi", "timeout": 999}),
    ],
)
def test_run_command_blocks_dangerous_commands_and_outside_cwd_before_approval(
    tmp_path: Path,
    bad_call: ToolCall,
) -> None:
    (tmp_path / ".git").mkdir()
    workspace = Workspace(tmp_path)
    prompted = False

    def spy_approve(_req: ApprovalRequest) -> bool:
        nonlocal prompted
        prompted = True
        return True

    registry = ToolRegistry(permission_manager=PermissionManager(spy_approve))
    register_command_tools(registry, workspace)

    result = registry.execute(bad_call)

    assert result.success is False
    assert prompted is False
