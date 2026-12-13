"""Offline unit tests for PermissionManager and ToolRegistry human-in-the-loop checks."""

from collections.abc import Mapping, Sequence
import json
from typing import Any

import pytest

from tui_agent.agent import Agent
from tui_agent.conversation import Conversation
from tui_agent.llm import LLMResponse, ToolCall
from tui_agent.permissions import (
    ApprovalRequest,
    PermissionLevel,
    PermissionManager,
)
from tui_agent.tools import ToolRegistrationError, ToolRegistry

SIMPLE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"target": {"type": "string"}},
    "required": ["target"],
    "additionalProperties": False,
}


def test_read_only_tool_is_approved_without_prompting() -> None:
    prompted = False

    def spy_handler(_req: ApprovalRequest) -> bool:
        nonlocal prompted
        prompted = True
        return False

    registry = ToolRegistry(permission_manager=PermissionManager(spy_handler))
    registry.register(
        "inspect",
        "Inspect target safely.",
        SIMPLE_SCHEMA,
        func=lambda target: f"inspected:{target}",
        permission=PermissionLevel.READ_ONLY,
    )

    result = registry.execute(
        ToolCall(id="c1", name="inspect", arguments={"target": "README.md"})
    )

    assert result.success is True
    assert result.output == "inspected:README.md"
    assert prompted is False


def test_sensitive_tool_defaults_to_deny_when_no_approval_handler() -> None:
    executed = False

    def spy_sensitive(target: str) -> str:
        nonlocal executed
        executed = True
        return target

    registry = ToolRegistry()
    registry.register(
        "modify",
        "Modify a target.",
        SIMPLE_SCHEMA,
        func=spy_sensitive,
        permission=PermissionLevel.SENSITIVE,
    )

    result = registry.execute(
        ToolCall(id="c2", name="modify", arguments={"target": "app.py"})
    )

    assert result.success is False
    assert result.error is not None
    assert "no approval handler" in result.error
    assert executed is False


def test_sensitive_tool_executes_only_when_approved() -> None:
    seen_requests: list[ApprovalRequest] = []
    executed_targets: list[str] = []

    def approve_only_safe(req: ApprovalRequest) -> bool:
        seen_requests.append(req)
        return req.arguments.get("target") == "allowed.py"

    registry = ToolRegistry(permission_manager=PermissionManager(approve_only_safe))
    registry.register(
        "modify",
        "Modify a target.",
        SIMPLE_SCHEMA,
        func=lambda target: (executed_targets.append(target), f"done:{target}")[1],
        permission=PermissionLevel.SENSITIVE,
    )

    denied = registry.execute(
        ToolCall(id="c_deny", name="modify", arguments={"target": "blocked.py"})
    )
    approved = registry.execute(
        ToolCall(id="c_ok", name="modify", arguments={"target": "allowed.py"})
    )

    assert denied.success is False
    assert denied.error is not None
    assert "Permission denied by user" in denied.error
    assert approved.success is True
    assert approved.output == "done:allowed.py"
    assert executed_targets == ["allowed.py"]
    assert len(seen_requests) == 2
    assert seen_requests[0].permission == PermissionLevel.SENSITIVE


@pytest.mark.parametrize("error_to_raise", [KeyboardInterrupt(), RuntimeError("boom")])
def test_approval_handler_interrupt_or_exception_fails_closed(
    error_to_raise: BaseException,
) -> None:
    executed = False

    def failing_handler(_req: ApprovalRequest) -> bool:
        raise error_to_raise

    def spy_sensitive(target: str) -> str:
        nonlocal executed
        executed = True
        return target

    registry = ToolRegistry(permission_manager=PermissionManager(failing_handler))
    registry.register(
        "modify",
        "Modify a target.",
        SIMPLE_SCHEMA,
        func=spy_sensitive,
        permission=PermissionLevel.SENSITIVE,
    )

    result = registry.execute(
        ToolCall(id="c_fail", name="modify", arguments={"target": "a.py"})
    )

    assert result.success is False
    assert result.error is not None
    assert "Permission denied" in result.error
    assert executed is False


def test_invalid_arguments_do_not_trigger_approval_prompt() -> None:
    prompted = False

    def spy_handler(_req: ApprovalRequest) -> bool:
        nonlocal prompted
        prompted = True
        return True

    registry = ToolRegistry(permission_manager=PermissionManager(spy_handler))
    registry.register(
        "modify",
        "Modify a target.",
        SIMPLE_SCHEMA,
        func=lambda target: target,
        permission=PermissionLevel.SENSITIVE,
    )

    # 缺少必填字段时，应在参数校验阶段直接失败，不打扰人工审批
    result = registry.execute(ToolCall(id="c_bad", name="modify", arguments={}))

    assert result.success is False
    assert result.error is not None
    assert "Invalid arguments" in result.error
    assert prompted is False


def test_register_rejects_invalid_permission_type() -> None:
    registry = ToolRegistry()
    with pytest.raises(ToolRegistrationError, match="PermissionLevel"):
        registry.register(
            "modify",
            "Modify a target.",
            SIMPLE_SCHEMA,
            func=lambda target: target,
            permission="sensitive",  # type: ignore[arg-type]
        )


def test_agent_receives_permission_denial_and_recovers() -> None:
    executed = False

    def spy_modify(target: str) -> str:
        nonlocal executed
        executed = True
        return target

    registry = ToolRegistry(permission_manager=PermissionManager(lambda _req: False))
    registry.register(
        "modify",
        "Modify a target.",
        SIMPLE_SCHEMA,
        func=spy_modify,
        permission=PermissionLevel.SENSITIVE,
    )

    seen_messages: list[list[dict[str, Any]]] = []

    class FakeClient:
        def __init__(self) -> None:
            self.step = 0

        def complete(
            self,
            messages: Sequence[Mapping[str, Any]],
            *,
            tools: Sequence[Mapping[str, Any]] | None = None,
        ) -> LLMResponse:
            seen_messages.append([dict(m) for m in messages])
            self.step += 1
            if self.step == 1:
                return LLMResponse(
                    content=None,
                    tool_calls=(
                        ToolCall(id="c_mod", name="modify", arguments={"target": "x.py"}),
                    ),
                    finish_reason="tool_calls",
                )
            return LLMResponse(
                content="Understood, I did not modify x.py because permission was denied.",
                finish_reason="stop",
            )

    conversation = Conversation(system_prompt=None)
    agent = Agent(FakeClient(), registry, conversation)  # type: ignore[arg-type]

    reply = agent.run("Modify x.py")

    assert "permission was denied" in reply.lower()
    assert executed is False
    tool_payload = json.loads(seen_messages[1][-1]["content"])
    assert tool_payload["ok"] is False
    assert "Permission denied by user" in tool_payload["error"]
    assert conversation.turn_count == 1
