"""Unit tests for Workspace path containment and sensitive-path protection."""

from pathlib import Path

import pytest

from tui_agent.workspace import Workspace, WorkspaceError


def test_workspace_init_rejects_missing_or_file_root(tmp_path: Path) -> None:
    missing = tmp_path / "does-not-exist"
    with pytest.raises(WorkspaceError, match="does not exist"):
        Workspace(missing)

    regular_file = tmp_path / "file.txt"
    regular_file.write_text("hi", encoding="utf-8")
    with pytest.raises(WorkspaceError, match="not a directory"):
        Workspace(regular_file)


def test_resolve_path_accepts_inside_relative_and_absolute_paths(tmp_path: Path) -> None:
    workspace = Workspace(tmp_path)
    sub = tmp_path / "src" / "app.py"
    sub.parent.mkdir()
    sub.write_text("print('ok')\n", encoding="utf-8")

    assert workspace.resolve_path(".") == workspace.root
    assert workspace.relative_path(workspace.root) == "."
    assert workspace.resolve_path("src/app.py") == sub.resolve()
    assert workspace.resolve_path(sub) == sub.resolve()
    assert workspace.relative_path(sub.resolve()) == "src/app.py"


def test_resolve_path_blocks_traversal_prefix_collision_and_outside_paths(
    tmp_path: Path,
) -> None:
    root = tmp_path / "project"
    root.mkdir()
    sibling_evil = tmp_path / "project-evil"
    sibling_evil.mkdir()
    evil_file = sibling_evil / "secret.txt"
    evil_file.write_text("top secret", encoding="utf-8")

    workspace = Workspace(root)

    with pytest.raises(WorkspaceError, match="outside the workspace"):
        workspace.resolve_path("../project-evil/secret.txt")

    with pytest.raises(WorkspaceError, match="outside the workspace"):
        workspace.resolve_path(evil_file)

    with pytest.raises(WorkspaceError, match="null bytes"):
        workspace.resolve_path("foo\x00bar")

    with pytest.raises(WorkspaceError, match="must not be empty"):
        workspace.resolve_path("   ")


def test_resolve_path_blocks_symlink_escape_outside_workspace(tmp_path: Path) -> None:
    root = tmp_path / "workspace"
    root.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("outside secret", encoding="utf-8")

    escape_link = root / "escape.txt"
    escape_link.symlink_to(outside)

    workspace = Workspace(root)
    with pytest.raises(WorkspaceError, match="outside the workspace"):
        workspace.resolve_readable_file("escape.txt")


@pytest.mark.parametrize(
    "relative_secret",
    [
        ".env",
        ".env.local",
        ".env.production",
        "keys/private.key",
        "certs/server.pem",
        "config.local.json",
        ".git/config",
    ],
)
def test_sensitive_paths_are_blocked_and_env_example_is_allowed(
    tmp_path: Path,
    relative_secret: str,
) -> None:
    secret_file = tmp_path / relative_secret
    secret_file.parent.mkdir(parents=True, exist_ok=True)
    secret_file.write_text("SECRET=value\n", encoding="utf-8")

    example_file = tmp_path / ".env.example"
    example_file.write_text("API_KEY=your-key\n", encoding="utf-8")

    workspace = Workspace(tmp_path)

    with pytest.raises(WorkspaceError, match="protected"):
        workspace.resolve_readable_file(relative_secret)

    # 即使通过工作区内部符号链接指向 .env，也必须被拦截
    alias = tmp_path / "innocent.txt"
    alias.symlink_to(secret_file)
    with pytest.raises(WorkspaceError, match="protected"):
        workspace.resolve_readable_file("innocent.txt")

    # .env.example 作为公开模板允许读取
    assert workspace.resolve_readable_file(".env.example") == example_file.resolve()


def test_resolve_directory_and_file_type_checks(tmp_path: Path) -> None:
    sub = tmp_path / "docs"
    sub.mkdir()
    readme = tmp_path / "README.md"
    readme.write_text("# Hi\n", encoding="utf-8")
    (tmp_path / ".git").mkdir()

    workspace = Workspace(tmp_path)

    assert workspace.resolve_directory("docs") == sub.resolve()
    with pytest.raises(WorkspaceError, match="not a directory"):
        workspace.resolve_directory("README.md")
    with pytest.raises(WorkspaceError, match="protected"):
        workspace.resolve_directory(".git")
    with pytest.raises(WorkspaceError, match="not a file"):
        workspace.resolve_readable_file("docs")
    with pytest.raises(WorkspaceError, match="File not found"):
        workspace.resolve_readable_file("missing.txt")
