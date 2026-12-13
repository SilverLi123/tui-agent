"""Offline unit tests for read-only workspace tools (list_files, read_file)."""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from tui_agent.agent import Agent
from tui_agent.conversation import Conversation
from tui_agent.llm import LLMResponse, ToolCall
from tui_agent.readonly_tools import (
    list_workspace_files,
    read_workspace_file,
    register_readonly_tools,
)
from tui_agent.tools import ToolRegistry
from tui_agent.workspace import Workspace


def _setup_sample_workspace(tmp_path: Path) -> Workspace:
    root = tmp_path / "repo"
    root.mkdir()
    (root / "README.md").write_text("# Demo\nLine 2\nLine 3\n", encoding="utf-8")
    (root / ".env").write_text("API_KEY=sk-real-secret\n", encoding="utf-8")
    (root / ".env.example").write_text("API_KEY=your-key-here\n", encoding="utf-8")
    (root / "secret.key").write_text("PRIVATE KEY\n", encoding="utf-8")

    (root / "src").mkdir()
    (root / "src" / "main.py").write_text("def run():\n    return 42\n", encoding="utf-8")
    (root / "src" / "nested").mkdir()
    (root / "src" / "nested" / "deep.py").write_text("x = 1\n", encoding="utf-8")

    # 噪声目录与 .git 目录应当在 list_files 中被自动忽略
    (root / ".git").mkdir()
    (root / ".git" / "config").write_text("[core]\n", encoding="utf-8")
    (root / ".venv").mkdir()
    (root / ".venv" / "python").write_text("", encoding="utf-8")
    (root / "__pycache__").mkdir()
    (root / "__pycache__" / "main.cpython-312.pyc").write_bytes(b"\x00\x01")
    (root / "demo.egg-info").mkdir()
    (root / "demo.egg-info" / "PKG-INFO").write_text("Name: demo\n", encoding="utf-8")

    return Workspace(root)


def test_register_readonly_tools_exposes_list_files_and_read_file(tmp_path: Path) -> None:
    workspace = _setup_sample_workspace(tmp_path)
    registry = ToolRegistry()
    register_readonly_tools(registry, workspace)

    assert registry.list_names() == ["list_files", "read_file"]
    definitions = registry.get_definitions()
    assert len(definitions) == 2
    assert definitions[0]["function"]["name"] == "list_files"
    assert definitions[1]["function"]["name"] == "read_file"


def test_list_files_filters_sensitive_ignored_and_escaping_symlinks(tmp_path: Path) -> None:
    workspace = _setup_sample_workspace(tmp_path)
    outside = tmp_path / "outside.txt"
    outside.write_text("nope", encoding="utf-8")
    (workspace.root / "escape_link.txt").symlink_to(outside)
    # 制造目录符号链接环，验证不会死循环
    (workspace.root / "src" / "loop_to_root").symlink_to(workspace.root)

    registry = ToolRegistry()
    register_readonly_tools(registry, workspace)

    result = registry.execute(ToolCall(id="c1", name="list_files", arguments={}))

    assert result.success is True
    entries = result.output["entries"]
    assert result.output["path"] == "."
    assert result.output["truncated"] is False
    assert "README.md" in entries
    assert ".env.example" in entries
    assert "src/" in entries
    assert "src/main.py" in entries
    assert "src/nested/" in entries
    # 默认 max_depth=2，不包含第 3 层文件
    assert "src/nested/deep.py" not in entries
    # 敏感文件、噪声目录和逃逸符号链接均不可见
    assert ".env" not in entries
    assert "secret.key" not in entries
    assert ".git/" not in entries
    assert ".venv/" not in entries
    assert "__pycache__/" not in entries
    assert "demo.egg-info/" not in entries
    assert "escape_link.txt" not in entries

    # 提高 max_depth=3 后可见深层文件
    deep_result = registry.execute(
        ToolCall(id="c2", name="list_files", arguments={"path": "src", "max_depth": 3})
    )
    assert deep_result.success is True
    assert "src/nested/deep.py" in deep_result.output["entries"]


def test_list_files_truncates_when_exceeding_max_entries(tmp_path: Path) -> None:
    for idx in range(10):
        (tmp_path / f"file_{idx:02d}.txt").write_text("ok", encoding="utf-8")
    workspace = Workspace(tmp_path)

    result = list_workspace_files(workspace, max_entries=3)

    assert result["count"] == 3
    assert result["truncated"] is True


def test_read_file_supports_full_read_line_range_and_empty_file(tmp_path: Path) -> None:
    workspace = _setup_sample_workspace(tmp_path)
    (workspace.root / "empty.txt").write_text("", encoding="utf-8")
    registry = ToolRegistry()
    register_readonly_tools(registry, workspace)

    full = registry.execute(
        ToolCall(id="r1", name="read_file", arguments={"path": "README.md"})
    )
    assert full.success is True
    assert full.output == {
        "path": "README.md",
        "start_line": 1,
        "end_line": 3,
        "total_lines": 3,
        "truncated": False,
        "content": "1: # Demo\n2: Line 2\n3: Line 3",
    }

    sliced = registry.execute(
        ToolCall(
            id="r2",
            name="read_file",
            arguments={"path": "README.md", "start_line": 2, "end_line": 2},
        )
    )
    assert sliced.success is True
    assert sliced.output["start_line"] == 2
    assert sliced.output["end_line"] == 2
    assert sliced.output["content"] == "2: Line 2"

    empty = registry.execute(
        ToolCall(id="r3", name="read_file", arguments={"path": "empty.txt"})
    )
    assert empty.success is True
    assert empty.output["total_lines"] == 0
    assert empty.output["content"] == ""


def test_read_file_enforces_line_char_size_binary_and_security_limits(
    tmp_path: Path,
) -> None:
    workspace = _setup_sample_workspace(tmp_path)
    (workspace.root / "long.txt").write_text(
        "\n".join(f"line {i}" for i in range(1, 21)),
        encoding="utf-8",
    )
    (workspace.root / "binary.bin").write_bytes(b"\x89PNG\r\n\x00\x01\x02")
    (workspace.root / "bad_utf8.txt").write_bytes(b"\xff\xfe\xfd")

    # 行数截断
    line_truncated = read_workspace_file(workspace, path="long.txt", max_lines=5)
    assert line_truncated["end_line"] == 5
    assert line_truncated["total_lines"] == 20
    assert line_truncated["truncated"] is True

    # 字符数截断
    char_truncated = read_workspace_file(workspace, path="long.txt", max_chars=25)
    assert char_truncated["truncated"] is True
    assert len(char_truncated["content"]) <= 25

    # 超大文件拒绝
    registry = ToolRegistry()
    register_readonly_tools(registry, workspace)

    # 通过 ToolRegistry 验证各种拒绝场景均返回 ToolResult(success=False)
    for bad_call, expected in [
        (ToolCall(id="e1", name="read_file", arguments={"path": ".env"}), "protected"),
        (ToolCall(id="e2", name="read_file", arguments={"path": "../outside.txt"}), "outside"),
        (ToolCall(id="e3", name="read_file", arguments={"path": "binary.bin"}), "binary"),
        (ToolCall(id="e4", name="read_file", arguments={"path": "bad_utf8.txt"}), "UTF-8"),
        (
            ToolCall(
                id="e5",
                name="read_file",
                arguments={"path": "README.md", "start_line": 3, "end_line": 2},
            ),
            "end_line",
        ),
        (
            ToolCall(
                id="e6",
                name="read_file",
                arguments={"path": "README.md", "start_line": 99},
            ),
            "exceeds total lines",
        ),
        (
            ToolCall(id="e7", name="list_files", arguments={"max_depth": 99}),
            "Invalid arguments",
        ),
    ]:
        res = registry.execute(bad_call)
        assert res.success is False
        assert res.error is not None
        assert expected in res.error

    # 直接测试文件体积上限拒绝
    try:
        read_workspace_file(workspace, path="long.txt", max_bytes=10)
        raise AssertionError("Expected WorkspaceError for oversized file")
    except Exception as exc:
        assert "too large" in str(exc)


def test_agent_uses_readonly_workspace_tools_end_to_end(tmp_path: Path) -> None:
    workspace = _setup_sample_workspace(tmp_path)
    registry = ToolRegistry()
    register_readonly_tools(registry, workspace)
    conversation = Conversation(system_prompt="Inspect workspace using tools.")

    class FakeClient:
        def __init__(self) -> None:
            self.step = 0
            self.seen_messages: list[list[dict[str, Any]]] = []

        def complete(
            self,
            messages: Sequence[Mapping[str, Any]],
            *,
            tools: Sequence[Mapping[str, Any]] | None = None,
        ) -> LLMResponse:
            self.seen_messages.append([dict(m) for m in messages])
            self.step += 1
            if self.step == 1:
                return LLMResponse(
                    content=None,
                    tool_calls=(ToolCall(id="t1", name="list_files", arguments={}),),
                    finish_reason="tool_calls",
                )
            if self.step == 2:
                return LLMResponse(
                    content=None,
                    tool_calls=(
                        ToolCall(id="t2", name="read_file", arguments={"path": "src/main.py"}),
                    ),
                    finish_reason="tool_calls",
                )
            return LLMResponse(
                content="src/main.py defines run() which returns 42.",
                finish_reason="stop",
            )

    fake_client = FakeClient()
    agent = Agent(fake_client, registry, conversation)  # type: ignore[arg-type]

    reply = agent.run("What does src/main.py do?")

    assert reply == "src/main.py defines run() which returns 42."
    assert len(fake_client.seen_messages) == 3
    assert "return 42" in fake_client.seen_messages[2][-1]["content"]
    assert conversation.turn_count == 1
