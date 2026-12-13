"""Permission levels and Human-in-the-Loop approval control for tool execution."""

from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from typing import Any


class PermissionLevel(str, Enum):
    """Risk classification for registered tools."""

    READ_ONLY = "read_only"
    SENSITIVE = "sensitive"


@dataclass(frozen=True)
class ApprovalRequest:
    """Structured context presented to a human approver before running a sensitive tool."""

    tool_name: str
    arguments: dict[str, Any]
    permission: PermissionLevel
    reason: str = ""
    preview: str | None = None


@dataclass(frozen=True)
class ApprovalDecision:
    """Outcome of a permission check."""

    approved: bool
    reason: str = ""


ApprovalHandler = Callable[[ApprovalRequest], bool]


class PermissionManager:
    """Enforce default-deny human approval policy for sensitive tool executions."""

    def __init__(
        self,
        approval_handler: ApprovalHandler | None = None,
    ) -> None:
        self.approval_handler: ApprovalHandler | None = approval_handler

    def check(self, request: ApprovalRequest) -> ApprovalDecision:
        """Return an ApprovalDecision for the requested tool execution."""
        if request.permission == PermissionLevel.READ_ONLY:
            return ApprovalDecision(approved=True)

        # 遵循最小权限与默认拒绝原则：未配置人工审批处理器时直接拒绝敏感操作
        if self.approval_handler is None:
            return ApprovalDecision(
                approved=False,
                reason=(
                    f"Permission denied: tool {request.tool_name!r} requires human "
                    "approval, but no approval handler is configured."
                ),
            )

        try:
            approved = bool(self.approval_handler(request))
        except KeyboardInterrupt:
            return ApprovalDecision(
                approved=False,
                reason=(
                    f"Permission denied: user cancelled approval for "
                    f"tool {request.tool_name!r}."
                ),
            )
        except Exception as exc:
            # 审批回调本身异常时必须安全失败（fail-closed），绝不能放行
            return ApprovalDecision(
                approved=False,
                reason=(
                    f"Permission denied: approval check failed for "
                    f"tool {request.tool_name!r} ({type(exc).__name__}): {exc}"
                ),
            )

        if not approved:
            return ApprovalDecision(
                approved=False,
                reason=f"Permission denied by user for tool {request.tool_name!r}.",
            )

        return ApprovalDecision(approved=True)
