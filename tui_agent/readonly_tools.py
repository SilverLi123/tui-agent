"""Read-only workspace tools (list_files, read_file) for ToolRegistry."""

from pathlib import Path
from typing import Any

from tui_agent.permissions import PermissionLevel
from tui_agent.tools import ToolRegistry
from tui_agent.workspace import Workspace, WorkspaceError

DEFAULT_LIST_DEPTH = 2
MAX_LIST_DEPTH = 5
MAX_LIST_ENTRIES = 200

MAX_FILE_BYTES = 256 * 1024
MAX_READ_LINES = 200
MAX_READ_CHARS = 20_000

LIST_FILES_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "path": {
            "type": "string",
            "description": (
                "Relative directory path inside the workspace. Defaults to '.' (workspace root)."
            ),
        },
        "max_depth": {
            "type": "integer",
            "minimum": 1,
            "maximum": MAX_LIST_DEPTH,
            "description": (
                f"Maximum directory traversal depth (1-{MAX_LIST_DEPTH}). "
                f"Defaults to {DEFAULT_LIST_DEPTH}."
            ),
        },
    },
    "required": [],
    "additionalProperties": False,
}

READ_FILE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "path": {
            "type": "string",
            "description": "Relative path to the UTF-8 text file inside the workspace.",
        },
        "start_line": {
            "type": "integer",
            "minimum": 1,
            "description": "1-based starting line number (inclusive). Defaults to 1.",
        },
        "end_line": {
            "type": "integer",
            "minimum": 1,
            "description": "1-based ending line number (inclusive). Optional.",
        },
    },
    "required": ["path"],
    "additionalProperties": False,
}


def list_workspace_files(
    workspace: Workspace,
    *,
    path: str = ".",
    max_depth: int = DEFAULT_LIST_DEPTH,
    max_entries: int = MAX_LIST_ENTRIES,
) -> dict[str, Any]:
    """List non-sensitive files and directories within the workspace up to max_depth."""
    target_dir = workspace.resolve_directory(path)
    entries: list[str] = []
    truncated = False

    def _walk(current_dir: Path, depth: int) -> None:
        nonlocal truncated
        children = sorted(
            current_dir.iterdir(),
            key=lambda item: (not item.is_dir(), item.name.lower()),
        )
        for child in children:
            resolved = child.resolve(strict=False)
            # 跳过逃逸出工作区的符号链接、悬空链接以及敏感路径
            if not resolved.is_relative_to(workspace.root):
                continue
            if not resolved.exists() or workspace.is_sensitive(resolved):
                continue

            rel_display = child.relative_to(workspace.root).as_posix()
            if resolved.is_dir():
                if workspace.is_ignored_dir(child.name):
                    continue
                if len(entries) >= max_entries:
                    truncated = True
                    return
                entries.append(f"{rel_display}/")
                # 不递归符号链接目录，避免目录符号链接成环导致死循环
                if depth < max_depth and not child.is_symlink():
                    _walk(child, depth + 1)
                    if truncated:
                        return
            else:
                if len(entries) >= max_entries:
                    truncated = True
                    return
                entries.append(rel_display)

    _walk(target_dir, depth=1)

    return {
        "path": workspace.relative_path(target_dir),
        "entries": entries,
        "count": len(entries),
        "truncated": truncated,
    }


def read_workspace_file(
    workspace: Workspace,
    *,
    path: str,
    start_line: int = 1,
    end_line: int | None = None,
    max_bytes: int = MAX_FILE_BYTES,
    max_lines: int = MAX_READ_LINES,
    max_chars: int = MAX_READ_CHARS,
) -> dict[str, Any]:
    """Read a UTF-8 text file inside the workspace with line and size safeguards."""
    file_path = workspace.resolve_readable_file(path)
    rel_path = workspace.relative_path(file_path)

    if end_line is not None and end_line < start_line:
        raise ValueError("end_line must be greater than or equal to start_line.")

    file_size = file_path.stat().st_size
    if file_size > max_bytes:
        raise WorkspaceError(
            f"File {rel_path!r} is too large to read ({file_size} bytes; "
            f"limit is {max_bytes} bytes)."
        )

    raw_bytes = file_path.read_bytes()
    if b"\x00" in raw_bytes:
        raise WorkspaceError(
            f"File {rel_path!r} appears to be a binary file and cannot be read as text."
        )

    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise WorkspaceError(
            f"File {rel_path!r} is not valid UTF-8 text."
        ) from exc

    lines = text.splitlines()
    total_lines = len(lines)
    if total_lines == 0:
        return {
            "path": rel_path,
            "start_line": 1,
            "end_line": 0,
            "total_lines": 0,
            "truncated": False,
            "content": "",
        }

    if start_line > total_lines:
        raise ValueError(
            f"start_line ({start_line}) exceeds total lines ({total_lines})."
        )

    requested_end = total_lines if end_line is None else min(end_line, total_lines)
    capped_end = min(requested_end, start_line + max_lines - 1)
    truncated = capped_end < requested_end

    formatted_lines: list[str] = []
    char_count = 0
    actual_end = start_line - 1
    for line_no in range(start_line, capped_end + 1):
        formatted = f"{line_no}: {lines[line_no - 1]}"
        projected = char_count + len(formatted) + (1 if formatted_lines else 0)
        if formatted_lines and projected > max_chars:
            truncated = True
            break
        if not formatted_lines and len(formatted) > max_chars:
            formatted_lines.append(formatted[:max_chars])
            actual_end = line_no
            truncated = True
            break
        formatted_lines.append(formatted)
        char_count = projected
        actual_end = line_no

    return {
        "path": rel_path,
        "start_line": start_line,
        "end_line": actual_end,
        "total_lines": total_lines,
        "truncated": truncated,
        "content": "\n".join(formatted_lines),
    }


def register_readonly_tools(registry: ToolRegistry, workspace: Workspace) -> None:
    """Register safe read-only workspace tools (list_files, read_file) into registry."""

    def list_files(path: str = ".", max_depth: int = DEFAULT_LIST_DEPTH) -> dict[str, Any]:
        return list_workspace_files(workspace, path=path, max_depth=max_depth)

    def read_file(
        path: str,
        start_line: int = 1,
        end_line: int | None = None,
    ) -> dict[str, Any]:
        return read_workspace_file(
            workspace,
            path=path,
            start_line=start_line,
            end_line=end_line,
        )

    registry.register(
        name="list_files",
        description="List non-sensitive files and subdirectories inside the workspace.",
        parameters=LIST_FILES_SCHEMA,
        func=list_files,
        permission=PermissionLevel.READ_ONLY,
    )
    registry.register(
        name="read_file",
        description=(
            "Read a UTF-8 text file inside the workspace with optional 1-based line range."
        ),
        parameters=READ_FILE_SCHEMA,
        func=read_file,
        permission=PermissionLevel.READ_ONLY,
    )
