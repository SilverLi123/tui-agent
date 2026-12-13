"""Offline unit tests for write_file, edit_file, diff preview, and approval gating."""

from pathlib import Path

from tui_agent.llm import ToolCall
from tui_agent.permissions import ApprovalRequest, PermissionLevel, PermissionManager
from tui_agent.tools import ToolRegistry
from tui_agent.workspace import Workspace
from tui_agent.write_tools import (
    build_unified_diff,
    register_write_tools,
    write_workspace_file,
)


def test_write_file_previews_diff_before_disk_write_and_respects_approval(
    tmp_path: Path,
) -> None:
    workspace = Workspace(tmp_path)
    seen_requests: list[ApprovalRequest] = []
    file_existed_during_prompt: list[bool] = []

    def approve(req: ApprovalRequest) -> bool:
        seen_requests.append(req)
        file_existed_during_prompt.append((tmp_path / "notes" / "todo.txt").exists())
        return True

    registry = ToolRegistry(permission_manager=PermissionManager(approve))
    register_write_tools(registry, workspace)

    assert registry.get("write_file").permission == PermissionLevel.SENSITIVE  # type: ignore[union-attr]
    assert registry.get("edit_file").permission == PermissionLevel.SENSITIVE  # type: ignore[union-attr]

    result = registry.execute(
        ToolCall(
            id="w1",
            name="write_file",
            arguments={"path": "notes/todo.txt", "content": "line 1\nline 2\n"},
        )
    )

    assert result.success is True
    assert result.output["created"] is True
    assert result.output["path"] == "notes/todo.txt"
    assert (tmp_path / "notes" / "todo.txt").read_text(encoding="utf-8") == "line 1\nline 2\n"
    # 审批弹窗触发时，文件尚未写入磁盘，且预览包含完整 unified diff
    assert file_existed_during_prompt == [False]
    assert len(seen_requests) == 1
    assert seen_requests[0].preview is not None
    assert "--- /dev/null" in seen_requests[0].preview
    assert "+++ b/notes/todo.txt" in seen_requests[0].preview
    assert "+line 1" in seen_requests[0].preview


def test_write_file_denied_or_default_deny_does_not_touch_disk(tmp_path: Path) -> None:
    target = tmp_path / "hello.txt"
    target.write_text("original\n", encoding="utf-8")
    workspace = Workspace(tmp_path)

    # 1. 未配置审批器：默认拒绝
    default_registry = ToolRegistry()
    register_write_tools(default_registry, workspace)
    res_default = default_registry.execute(
        ToolCall(
            id="w_def",
            name="write_file",
            arguments={"path": "hello.txt", "content": "hacked\n"},
        )
    )
    assert res_default.success is False
    assert "no approval handler" in (res_default.error or "")
    assert target.read_text(encoding="utf-8") == "original\n"

    # 2. 用户拒绝
    deny_registry = ToolRegistry(permission_manager=PermissionManager(lambda _req: False))
    register_write_tools(deny_registry, workspace)
    res_deny = deny_registry.execute(
        ToolCall(
            id="w_deny",
            name="write_file",
            arguments={"path": "hello.txt", "content": "changed\n"},
        )
    )
    assert res_deny.success is False
    assert "Permission denied by user" in (res_deny.error or "")
    assert target.read_text(encoding="utf-8") == "original\n"


def test_edit_file_replaces_exact_text_and_supports_replace_all(tmp_path: Path) -> None:
    target = tmp_path / "app.py"
    target.write_text("x = 1\ny = 1\n", encoding="utf-8")
    workspace = Workspace(tmp_path)
    previews: list[str | None] = []

    def approve(req: ApprovalRequest) -> bool:
        previews.append(req.preview)
        return True

    registry = ToolRegistry(permission_manager=PermissionManager(approve))
    register_write_tools(registry, workspace)

    # 单次精确替换
    single = registry.execute(
        ToolCall(
            id="e1",
            name="edit_file",
            arguments={"path": "app.py", "old_text": "x = 1", "new_text": "x = 2"},
        )
    )
    assert single.success is True
    assert single.output["replacements"] == 1
    assert target.read_text(encoding="utf-8") == "x = 2\ny = 1\n"
    assert previews[0] is not None
    assert "-x = 1" in previews[0]
    assert "+x = 2" in previews[0]

    # 匹配多次且 replace_all=False 时，预览阶段直接报错，不打扰人工审批
    target.write_text("foo\nfoo\n", encoding="utf-8")
    prompt_count_before = len(previews)
    ambiguous = registry.execute(
        ToolCall(
            id="e2",
            name="edit_file",
            arguments={"path": "app.py", "old_text": "foo", "new_text": "bar"},
        )
    )
    assert ambiguous.success is False
    assert "matched 2 times" in (ambiguous.error or "")
    assert len(previews) == prompt_count_before
    assert target.read_text(encoding="utf-8") == "foo\nfoo\n"

    # replace_all=True 全部替换
    all_res = registry.execute(
        ToolCall(
            id="e3",
            name="edit_file",
            arguments={
                "path": "app.py",
                "old_text": "foo",
                "new_text": "bar",
                "replace_all": True,
            },
        )
    )
    assert all_res.success is True
    assert all_res.output["replacements"] == 2
    assert target.read_text(encoding="utf-8") == "bar\nbar\n"


def test_write_and_edit_block_sensitive_outside_symlink_and_binary_before_approval(
    tmp_path: Path,
) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    (root / "escape_dir").symlink_to(outside_dir)
    (root / ".env").write_text("API_KEY=real\n", encoding="utf-8")
    (root / ".git").mkdir()
    (root / ".git" / "config").write_text("[core]\n", encoding="utf-8")
    (root / "img.bin").write_bytes(b"\x89PNG\x00\x01")
    (root / "ok.txt").write_text("hello\n", encoding="utf-8")

    workspace = Workspace(root)
    prompted = False

    def spy_approve(_req: ApprovalRequest) -> bool:
        nonlocal prompted
        prompted = True
        return True

    registry = ToolRegistry(permission_manager=PermissionManager(spy_approve))
    register_write_tools(registry, workspace)

    blocked_calls = [
        ToolCall(id="b1", name="write_file", arguments={"path": ".env", "content": "x"}),
        ToolCall(
            id="b2", name="write_file", arguments={"path": ".git/hooks/x", "content": "x"}
        ),
        ToolCall(
            id="b3", name="write_file", arguments={"path": "../pwn.txt", "content": "x"}
        ),
        ToolCall(
            id="b4",
            name="write_file",
            arguments={"path": "escape_dir/pwn.txt", "content": "x"},
        ),
        ToolCall(
            id="b5", name="write_file", arguments={"path": "ok.txt", "content": "a\x00b"}
        ),
        ToolCall(
            id="b6",
            name="edit_file",
            arguments={"path": "img.bin", "old_text": "PNG", "new_text": "JPG"},
        ),
        ToolCall(
            id="b7",
            name="edit_file",
            arguments={"path": "ok.txt", "old_text": "missing", "new_text": "new"},
        ),
    ]

    for call in blocked_calls:
        res = registry.execute(call)
        assert res.success is False

    # 所有非法写入/编辑都在预览校验阶段拦截，绝不打扰人工审批，也不污染磁盘
    assert prompted is False
    assert (root / ".env").read_text(encoding="utf-8") == "API_KEY=real\n"
    assert not (outside_dir / "pwn.txt").exists()


def test_build_unified_diff_handles_no_changes_and_truncation(tmp_path: Path) -> None:
    assert build_unified_diff("a.txt", "same\n", "same\n") == "(no changes)"

    old = "\n".join(f"old {i}" for i in range(30))
    new = "\n".join(f"new {i}" for i in range(30))
    truncated = build_unified_diff("a.txt", old, new, max_lines=10)
    assert "truncated" in truncated

    workspace = Workspace(tmp_path)
    try:
        write_workspace_file(workspace, path="big.txt", content="x" * 100, max_bytes=20)
        raise AssertionError("Expected WorkspaceError for oversized write")
    except Exception as exc:
        assert "exceeds size limit" in str(exc)
