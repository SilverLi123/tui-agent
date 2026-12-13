"""Sensitive workspace file-editing tools (write_file, edit_file) with unified diff preview."""

import difflib
from pathlib import Path
from typing import Any

from tui_agent.permissions import PermissionLevel
from tui_agent.tools import ToolRegistry
from tui_agent.workspace import Workspace, WorkspaceError

MAX_WRITE_BYTES = 256 * 1024
MAX_DIFF_PREVIEW_LINES = 120

WRITE_FILE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "path": {
            "type": "string",
            "description": "Relative path to create or overwrite inside the workspace.",
        },
        "content": {
            "type": "string",
            "description": "Full UTF-8 text content to write to the file.",
        },
    },
    "required": ["path", "content"],
    "additionalProperties": False,
}

EDIT_FILE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "path": {
            "type": "string",
            "description": "Relative path to an existing UTF-8 text file inside the workspace.",
        },
        "old_text": {
            "type": "string",
            "minLength": 1,
            "description": "Exact existing text snippet to replace.",
        },
        "new_text": {
            "type": "string",
            "description": "Replacement text snippet.",
        },
        "replace_all": {
            "type": "boolean",
            "description": (
                "If true, replace every occurrence of old_text; otherwise require "
                "old_text to match exactly once. Defaults to false."
            ),
        },
    },
    "required": ["path", "old_text", "new_text"],
    "additionalProperties": False,
}


def build_unified_diff(
    rel_path: str,
    old_text: str,
    new_text: str,
    *,
    is_new_file: bool = False,
    max_lines: int = MAX_DIFF_PREVIEW_LINES,
) -> str:
    """Build a readable unified diff string capped at max_lines."""
    if not is_new_file and old_text == new_text:
        return "(no changes)"

    from_label = "/dev/null" if is_new_file else f"a/{rel_path}"
    to_label = f"b/{rel_path}"
    diff_lines = list(
        difflib.unified_diff(
            old_text.splitlines(),
            new_text.splitlines(),
            fromfile=from_label,
            tofile=to_label,
            lineterm="",
        )
    )
    if not diff_lines:
        return f"--- {from_label}\n+++ {to_label}\n(trailing newline change only)"

    if len(diff_lines) > max_lines:
        omitted = len(diff_lines) - max_lines
        diff_lines = diff_lines[:max_lines] + [
            f"... ({omitted} more diff line(s) truncated)"
        ]
    return "\n".join(diff_lines)


def _validate_utf8_content(content: str, rel_path: str, max_bytes: int) -> int:
    if "\x00" in content:
        raise WorkspaceError(
            f"Content for {rel_path!r} contains null bytes and cannot be written as text."
        )
    byte_length = len(content.encode("utf-8"))
    if byte_length > max_bytes:
        raise WorkspaceError(
            f"Content for {rel_path!r} exceeds size limit ({byte_length} bytes; "
            f"limit is {max_bytes} bytes)."
        )
    return byte_length


def _read_existing_utf8(file_path: Path, rel_path: str, max_bytes: int) -> str:
    size = file_path.stat().st_size
    if size > max_bytes:
        raise WorkspaceError(
            f"File {rel_path!r} is too large to edit ({size} bytes; "
            f"limit is {max_bytes} bytes)."
        )
    raw = file_path.read_bytes()
    if b"\x00" in raw:
        raise WorkspaceError(
            f"File {rel_path!r} appears to be binary and cannot be edited as text."
        )
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise WorkspaceError(
            f"File {rel_path!r} is not valid UTF-8 text."
        ) from exc


def _prepare_write(
    workspace: Workspace,
    *,
    path: str,
    content: str,
    max_bytes: int = MAX_WRITE_BYTES,
) -> tuple[Path, str, bool, int, str]:
    file_path = workspace.resolve_writable_file(path)
    rel_path = workspace.relative_path(file_path)
    byte_length = _validate_utf8_content(content, rel_path, max_bytes)

    existed = file_path.exists()
    old_text = _read_existing_utf8(file_path, rel_path, max_bytes) if existed else ""
    diff_text = build_unified_diff(
        rel_path,
        old_text,
        content,
        is_new_file=not existed,
    )
    return file_path, rel_path, not existed, byte_length, diff_text


def _prepare_edit(
    workspace: Workspace,
    *,
    path: str,
    old_text: str,
    new_text: str,
    replace_all: bool = False,
    max_bytes: int = MAX_WRITE_BYTES,
) -> tuple[Path, str, str, int, int, str]:
    if not old_text:
        raise ValueError("old_text must not be empty.")

    file_path = workspace.resolve_readable_file(path)
    rel_path = workspace.relative_path(file_path)
    original = _read_existing_utf8(file_path, rel_path, max_bytes)

    occurrences = original.count(old_text)
    if occurrences == 0:
        raise ValueError(f"old_text was not found in {rel_path!r}.")
    if occurrences > 1 and not replace_all:
        raise ValueError(
            f"old_text matched {occurrences} times in {rel_path!r}; "
            "provide more surrounding context or set replace_all=true."
        )

    updated = (
        original.replace(old_text, new_text)
        if replace_all
        else original.replace(old_text, new_text, 1)
    )
    replacements = occurrences if replace_all else 1
    byte_length = _validate_utf8_content(updated, rel_path, max_bytes)
    diff_text = build_unified_diff(rel_path, original, updated)
    return file_path, rel_path, updated, replacements, byte_length, diff_text


def preview_write_workspace_file(
    workspace: Workspace,
    *,
    path: str,
    content: str,
    max_bytes: int = MAX_WRITE_BYTES,
) -> str:
    """Compute a unified diff preview for write_file without touching disk."""
    _, _, _, _, diff_text = _prepare_write(
        workspace,
        path=path,
        content=content,
        max_bytes=max_bytes,
    )
    return diff_text


def write_workspace_file(
    workspace: Workspace,
    *,
    path: str,
    content: str,
    max_bytes: int = MAX_WRITE_BYTES,
) -> dict[str, Any]:
    """Create or overwrite a UTF-8 file inside the workspace and return its diff."""
    file_path, rel_path, created, byte_length, diff_text = _prepare_write(
        workspace,
        path=path,
        content=content,
        max_bytes=max_bytes,
    )
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text(content, encoding="utf-8")
    return {
        "path": rel_path,
        "created": created,
        "bytes_written": byte_length,
        "diff": diff_text,
    }


def preview_edit_workspace_file(
    workspace: Workspace,
    *,
    path: str,
    old_text: str,
    new_text: str,
    replace_all: bool = False,
    max_bytes: int = MAX_WRITE_BYTES,
) -> str:
    """Compute a unified diff preview for edit_file without touching disk."""
    _, _, _, _, _, diff_text = _prepare_edit(
        workspace,
        path=path,
        old_text=old_text,
        new_text=new_text,
        replace_all=replace_all,
        max_bytes=max_bytes,
    )
    return diff_text


def edit_workspace_file(
    workspace: Workspace,
    *,
    path: str,
    old_text: str,
    new_text: str,
    replace_all: bool = False,
    max_bytes: int = MAX_WRITE_BYTES,
) -> dict[str, Any]:
    """Apply an exact text replacement inside an existing workspace file."""
    file_path, rel_path, updated, replacements, byte_length, diff_text = _prepare_edit(
        workspace,
        path=path,
        old_text=old_text,
        new_text=new_text,
        replace_all=replace_all,
        max_bytes=max_bytes,
    )
    file_path.write_text(updated, encoding="utf-8")
    return {
        "path": rel_path,
        "replacements": replacements,
        "bytes_written": byte_length,
        "diff": diff_text,
    }


def register_write_tools(registry: ToolRegistry, workspace: Workspace) -> None:
    """Register sensitive file-editing tools (write_file, edit_file) with diff previews."""

    def write_file(path: str, content: str) -> dict[str, Any]:
        return write_workspace_file(workspace, path=path, content=content)

    def preview_write(path: str, content: str) -> str:
        return preview_write_workspace_file(workspace, path=path, content=content)

    def edit_file(
        path: str,
        old_text: str,
        new_text: str,
        replace_all: bool = False,
    ) -> dict[str, Any]:
        return edit_workspace_file(
            workspace,
            path=path,
            old_text=old_text,
            new_text=new_text,
            replace_all=replace_all,
        )

    def preview_edit(
        path: str,
        old_text: str,
        new_text: str,
        replace_all: bool = False,
    ) -> str:
        return preview_edit_workspace_file(
            workspace,
            path=path,
            old_text=old_text,
            new_text=new_text,
            replace_all=replace_all,
        )

    registry.register(
        name="write_file",
        description=(
            "Create or overwrite a UTF-8 text file inside the workspace (requires approval)."
        ),
        parameters=WRITE_FILE_SCHEMA,
        func=write_file,
        permission=PermissionLevel.SENSITIVE,
        preview_func=preview_write,
    )
    registry.register(
        name="edit_file",
        description=(
            "Replace exact text in an existing UTF-8 file inside the workspace (requires approval)."
        ),
        parameters=EDIT_FILE_SCHEMA,
        func=edit_file,
        permission=PermissionLevel.SENSITIVE,
        preview_func=preview_edit,
    )
