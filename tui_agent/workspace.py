"""Workspace isolation boundary and sensitive path protection."""

from pathlib import Path

IGNORED_DIR_NAMES: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "__pycache__",
        ".pytest_cache",
        "node_modules",
        ".mypy_cache",
        ".ruff_cache",
    }
)
IGNORED_DIR_SUFFIXES: tuple[str, ...] = (".egg-info",)

SENSITIVE_DIR_NAMES: frozenset[str] = frozenset({".git"})
SENSITIVE_FILE_NAMES: frozenset[str] = frozenset({"config.local.json"})
SENSITIVE_FILE_SUFFIXES: tuple[str, ...] = (".pem", ".key")
ALLOWED_ENV_FILES: frozenset[str] = frozenset({".env.example"})


class WorkspaceError(RuntimeError):
    """Raised when a path violates workspace isolation or access constraints."""


class Workspace:
    """Enforce directory containment and sensitive-path rules for a workspace root."""

    def __init__(self, root: str | Path) -> None:
        if not isinstance(root, (str, Path)):
            raise WorkspaceError("Workspace root must be a string or Path.")

        raw_root = Path(root).expanduser()
        if not raw_root.exists():
            raise WorkspaceError(f"Workspace root does not exist: {root!r}.")
        if not raw_root.is_dir():
            raise WorkspaceError(f"Workspace root is not a directory: {root!r}.")

        self._root: Path = raw_root.resolve(strict=True)

    @property
    def root(self) -> Path:
        """Return the canonical resolved workspace root directory."""
        return self._root

    def resolve_path(self, user_path: str | Path) -> Path:
        """Resolve a path and verify it stays strictly inside the workspace root.

        Uses Path.resolve() + is_relative_to() to defeat both '..' traversal
        and symbolic link escapes outside the workspace.
        """
        if not isinstance(user_path, (str, Path)):
            raise WorkspaceError("Path must be a string or Path.")

        raw_str = str(user_path)
        if "\x00" in raw_str:
            raise WorkspaceError("Path must not contain null bytes.")
        if not raw_str.strip():
            raise WorkspaceError("Path must not be empty.")

        raw_path = Path(raw_str)
        candidate = (
            raw_path.resolve(strict=False)
            if raw_path.is_absolute()
            else (self._root / raw_path).resolve(strict=False)
        )

        # 使用 is_relative_to 而非字符串前缀判断，避免 /work/app 与 /work/app-evil 碰撞
        if not candidate.is_relative_to(self._root):
            raise WorkspaceError(
                f"Access denied: path {raw_str!r} is outside the workspace."
            )

        return candidate

    def relative_path(self, resolved_path: Path) -> str:
        """Return a POSIX-style path relative to the workspace root ('.' for root)."""
        rel = resolved_path.relative_to(self._root)
        return "." if rel == Path(".") else rel.as_posix()

    def is_ignored_dir(self, dir_name: str) -> bool:
        """Return True if a directory name should be skipped during directory listing."""
        lowered = dir_name.lower()
        return lowered in IGNORED_DIR_NAMES or any(
            lowered.endswith(suffix) for suffix in IGNORED_DIR_SUFFIXES
        )

    def is_sensitive(self, resolved_path: Path) -> bool:
        """Return True if a resolved path points to a protected sensitive file or directory."""
        if not resolved_path.is_relative_to(self._root):
            return True

        rel = resolved_path.relative_to(self._root)
        if rel == Path("."):
            return False

        # 拦截 .git 内部路径（例如 .git/config 可能包含凭据）
        if any(part.lower() in SENSITIVE_DIR_NAMES for part in rel.parts):
            return True

        name = resolved_path.name.lower()
        if name in ALLOWED_ENV_FILES:
            return False
        if name == ".env" or name.startswith(".env."):
            return True
        if name in SENSITIVE_FILE_NAMES:
            return True
        if any(name.endswith(suffix) for suffix in SENSITIVE_FILE_SUFFIXES):
            return True

        return False

    def resolve_directory(self, user_path: str | Path = ".") -> Path:
        """Resolve an existing, non-sensitive directory inside the workspace."""
        resolved = self.resolve_path(user_path)
        if self.is_sensitive(resolved):
            raise WorkspaceError(
                f"Access denied: {self.relative_path(resolved)!r} is a protected path."
            )
        if not resolved.exists():
            raise WorkspaceError(f"Directory not found: {str(user_path)!r}.")
        if not resolved.is_dir():
            raise WorkspaceError(f"Path is not a directory: {str(user_path)!r}.")
        return resolved

    def resolve_readable_file(self, user_path: str | Path) -> Path:
        """Resolve an existing, non-sensitive regular file inside the workspace."""
        resolved = self.resolve_path(user_path)
        if self.is_sensitive(resolved):
            raise WorkspaceError(
                f"Access denied: {self.relative_path(resolved)!r} is a protected sensitive path."
            )
        if not resolved.exists():
            raise WorkspaceError(f"File not found: {str(user_path)!r}.")
        if not resolved.is_file():
            raise WorkspaceError(f"Path is not a file: {str(user_path)!r}.")
        return resolved

    def resolve_writable_file(self, user_path: str | Path) -> Path:
        """Resolve a non-sensitive target file path inside the workspace for creation or overwrite."""
        resolved = self.resolve_path(user_path)
        if resolved == self._root:
            raise WorkspaceError("Cannot write to the workspace root directory.")
        if self.is_sensitive(resolved):
            raise WorkspaceError(
                f"Access denied: {self.relative_path(resolved)!r} is a protected sensitive path."
            )
        if resolved.exists() and resolved.is_dir():
            raise WorkspaceError(f"Path is a directory, not a file: {str(user_path)!r}.")
        return resolved
