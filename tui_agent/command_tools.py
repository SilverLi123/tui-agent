"""Controlled workspace shell command execution tool (run_command)."""

import os
import re
import subprocess
from typing import Any

from tui_agent.permissions import PermissionLevel
from tui_agent.tools import ToolRegistry
from tui_agent.workspace import Workspace, WorkspaceError

DEFAULT_COMMAND_TIMEOUT = 15
MIN_COMMAND_TIMEOUT = 1
MAX_COMMAND_TIMEOUT = 60
MAX_COMMAND_OUTPUT_CHARS = 8_000

# 禁止传递给子进程的敏感环境变量名，降低通过命令打印泄露密钥的风险
STRIPPED_ENV_VARS: frozenset[str] = frozenset(
    {
        "API_KEY",
        "OPENAI_API_KEY",
        "DEEPSEEK_API_KEY",
        "ANTHROPIC_API_KEY",
    }
)

# 纵深防御：即使有人工作业审批，仍直接拦截明显灾难性的系统破坏命令
BLOCKED_COMMAND_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r"\brm\s+-[a-zA-Z]*[rf][a-zA-Z]*\s+/(?:\*|\s|$)"),
        "Recursive deletion targeting root '/' is blocked.",
    ),
    (
        re.compile(r":\(\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;\s*:"),
        "Fork bomb pattern is blocked.",
    ),
    (
        re.compile(r"\b(?:mkfs(?:\.[a-z0-9]+)?|shutdown|reboot|poweroff)\b"),
        "System-level destructive power/filesystem command is blocked.",
    ),
    (
        re.compile(r"\bdd\b[^\n]*\bof=/dev/"),
        "Raw block device overwrite with dd is blocked.",
    ),
)

RUN_COMMAND_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "command": {
            "type": "string",
            "minLength": 1,
            "description": "Shell command to execute inside the workspace.",
        },
        "cwd": {
            "type": "string",
            "description": (
                "Relative working directory inside the workspace. "
                "Defaults to '.' (workspace root)."
            ),
        },
        "timeout": {
            "type": "integer",
            "minimum": MIN_COMMAND_TIMEOUT,
            "maximum": MAX_COMMAND_TIMEOUT,
            "description": (
                f"Execution timeout in seconds ({MIN_COMMAND_TIMEOUT}-{MAX_COMMAND_TIMEOUT}). "
                f"Defaults to {DEFAULT_COMMAND_TIMEOUT}."
            ),
        },
    },
    "required": ["command"],
    "additionalProperties": False,
}


def _validate_command_text(command: str) -> str:
    if "\x00" in command:
        raise WorkspaceError("Command must not contain null bytes.")
    cleaned = command.strip()
    if not cleaned:
        raise ValueError("command must not be empty.")
    for pattern, reason in BLOCKED_COMMAND_PATTERNS:
        if pattern.search(cleaned):
            raise WorkspaceError(f"Blocked dangerous command: {reason}")
    return cleaned


def _validate_timeout(timeout: int) -> int:
    if (
        isinstance(timeout, bool)
        or not isinstance(timeout, int)
        or not (MIN_COMMAND_TIMEOUT <= timeout <= MAX_COMMAND_TIMEOUT)
    ):
        raise ValueError(
            f"timeout must be an integer between {MIN_COMMAND_TIMEOUT} "
            f"and {MAX_COMMAND_TIMEOUT} seconds."
        )
    return timeout


def _build_safe_env() -> dict[str, str]:
    """Return a copy of os.environ with common API key variables stripped."""
    return {
        key: value
        for key, value in os.environ.items()
        if key.upper() not in STRIPPED_ENV_VARS
    }


def _truncate_output(text: str, max_chars: int) -> tuple[str, bool]:
    if len(text) <= max_chars:
        return text, False
    return f"{text[:max_chars]}\n... (output truncated)", True


def _coerce_stream_text(value: str | bytes | None) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value


def preview_run_workspace_command(
    workspace: Workspace,
    *,
    command: str,
    cwd: str = ".",
    timeout: int = DEFAULT_COMMAND_TIMEOUT,
) -> str:
    """Validate command & cwd and return a human-readable approval preview."""
    cleaned_command = _validate_command_text(command)
    valid_timeout = _validate_timeout(timeout)
    resolved_cwd = workspace.resolve_directory(cwd)
    rel_cwd = workspace.relative_path(resolved_cwd)
    return (
        f"Command: {cleaned_command}\n"
        f"Working Directory: {rel_cwd} ({resolved_cwd})\n"
        f"Timeout: {valid_timeout}s"
    )


def run_workspace_command(
    workspace: Workspace,
    *,
    command: str,
    cwd: str = ".",
    timeout: int = DEFAULT_COMMAND_TIMEOUT,
    max_output_chars: int = MAX_COMMAND_OUTPUT_CHARS,
) -> dict[str, Any]:
    """Execute a shell command inside the workspace with timeout and output limits."""
    cleaned_command = _validate_command_text(command)
    valid_timeout = _validate_timeout(timeout)
    resolved_cwd = workspace.resolve_directory(cwd)
    rel_cwd = workspace.relative_path(resolved_cwd)

    try:
        completed = subprocess.run(
            cleaned_command,
            shell=True,
            cwd=resolved_cwd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=valid_timeout,
            env=_build_safe_env(),
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        stdout, out_trunc = _truncate_output(
            _coerce_stream_text(exc.stdout),
            max_output_chars,
        )
        stderr, err_trunc = _truncate_output(
            _coerce_stream_text(exc.stderr),
            max_output_chars,
        )
        return {
            "command": cleaned_command,
            "cwd": rel_cwd,
            "exit_code": None,
            "timed_out": True,
            "stdout": stdout,
            "stderr": stderr,
            "truncated": out_trunc or err_trunc,
        }

    stdout, out_trunc = _truncate_output(completed.stdout, max_output_chars)
    stderr, err_trunc = _truncate_output(completed.stderr, max_output_chars)
    return {
        "command": cleaned_command,
        "cwd": rel_cwd,
        "exit_code": completed.returncode,
        "timed_out": False,
        "stdout": stdout,
        "stderr": stderr,
        "truncated": out_trunc or err_trunc,
    }


def register_command_tools(registry: ToolRegistry, workspace: Workspace) -> None:
    """Register the sensitive run_command tool into ToolRegistry."""

    def run_command(
        command: str,
        cwd: str = ".",
        timeout: int = DEFAULT_COMMAND_TIMEOUT,
    ) -> dict[str, Any]:
        return run_workspace_command(
            workspace,
            command=command,
            cwd=cwd,
            timeout=timeout,
        )

    def preview_command(
        command: str,
        cwd: str = ".",
        timeout: int = DEFAULT_COMMAND_TIMEOUT,
    ) -> str:
        return preview_run_workspace_command(
            workspace,
            command=command,
            cwd=cwd,
            timeout=timeout,
        )

    registry.register(
        name="run_command",
        description=(
            "Run a shell command inside the workspace with timeout and output limits "
            "(requires approval)."
        ),
        parameters=RUN_COMMAND_SCHEMA,
        func=run_command,
        permission=PermissionLevel.SENSITIVE,
        preview_func=preview_command,
    )
