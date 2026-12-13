"""Explicit whitelist Tool Registry for registering, validating, and executing tools."""

from collections.abc import Callable, Mapping
import copy
from dataclasses import dataclass
import inspect
import json
import re
from typing import Any

from jsonschema import Draft7Validator, SchemaError

from tui_agent.llm import ToolCall
from tui_agent.permissions import (
    ApprovalRequest,
    PermissionLevel,
    PermissionManager,
)

# 遵循 OpenAI 工具命名约定：1-64 位字母、数字、下划线或连字符
TOOL_NAME_PATTERN = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")


class ToolError(RuntimeError):
    """Base exception raised by the tool registry module."""


class ToolRegistrationError(ToolError):
    """Raised when registering an invalid or duplicate tool."""


@dataclass(frozen=True)
class ToolDefinition:
    """Metadata and callable backing one explicitly registered tool."""

    name: str
    description: str
    parameters: dict[str, Any]
    func: Callable[..., Any]
    permission: PermissionLevel = PermissionLevel.READ_ONLY
    preview_func: Callable[..., str | None] | None = None

    def to_openai_tool(self) -> dict[str, Any]:
        """Export an OpenAI Chat Completions tool schema dict."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                # 深拷贝 Schema，防止外部修改返回结果影响注册表内部状态
                "parameters": copy.deepcopy(self.parameters),
            },
        }


@dataclass(frozen=True)
class ToolResult:
    """Unified execution result returned by ToolRegistry.execute()."""

    tool_call_id: str
    tool_name: str
    success: bool
    output: Any = None
    error: str | None = None

    def format_content(self) -> str:
        """Serialize the result or error into a JSON string for LLM consumption."""
        if self.success:
            payload: dict[str, Any] = {"ok": True, "result": self.output}
        else:
            payload = {"ok": False, "error": self.error or "Unknown tool error."}
        return json.dumps(payload, ensure_ascii=False, default=str)

    def to_message(self) -> dict[str, str]:
        """Convert to an OpenAI-compatible role='tool' message dict."""
        return {
            "role": "tool",
            "tool_call_id": self.tool_call_id,
            "name": self.tool_name,
            "content": self.format_content(),
        }


def _validate_tool_name(name: Any) -> str:
    if not isinstance(name, str) or not name.strip():
        raise ToolRegistrationError("Tool name must be a non-empty string.")
    if name != name.strip() or not TOOL_NAME_PATTERN.fullmatch(name):
        raise ToolRegistrationError(
            f"Invalid tool name {name!r}: must match ^[a-zA-Z0-9_-]{{1,64}}$."
        )
    return name


def _validate_parameters_schema(parameters: Any) -> dict[str, Any]:
    if not isinstance(parameters, Mapping):
        raise ToolRegistrationError("Tool parameters must be a JSON Schema dict.")

    schema = copy.deepcopy(dict(parameters))
    if schema.get("type") != "object":
        raise ToolRegistrationError(
            "Tool parameters JSON Schema must declare top-level 'type': 'object'."
        )

    try:
        Draft7Validator.check_schema(schema)
    except SchemaError as exc:
        raise ToolRegistrationError(
            f"Invalid tool parameters JSON Schema: {exc.message}"
        ) from exc

    return schema


def _format_validation_errors(
    validator: Draft7Validator,
    arguments: dict[str, Any],
) -> str | None:
    """Validate arguments against JSON Schema and return a readable summary if invalid."""
    errors = sorted(
        validator.iter_errors(arguments),
        key=lambda err: ([str(part) for part in err.path], err.message),
    )
    if not errors:
        return None

    parts: list[str] = []
    for err in errors:
        if err.path:
            field_path = ".".join(str(part) for part in err.path)
            parts.append(f"{field_path}: {err.message}")
        else:
            parts.append(err.message)
    return "; ".join(parts)


class ToolRegistry:
    """Whitelist registry that stores, validates, and executes registered Python functions."""

    def __init__(
        self,
        permission_manager: PermissionManager | None = None,
    ) -> None:
        self._tools: dict[str, ToolDefinition] = {}
        self._validators: dict[str, Draft7Validator] = {}
        # 默认使用无审批处理器的 PermissionManager（对 SENSITIVE 工具默认拒绝）
        self.permission_manager = (
            permission_manager if permission_manager is not None else PermissionManager()
        )

    def register(
        self,
        name: str,
        description: str,
        parameters: Mapping[str, Any],
        func: Callable[..., Any],
        *,
        permission: PermissionLevel = PermissionLevel.READ_ONLY,
        preview_func: Callable[..., str | None] | None = None,
    ) -> ToolDefinition:
        """Register a Python callable with its OpenAI-compatible JSON Schema."""
        valid_name = _validate_tool_name(name)
        if valid_name in self._tools:
            raise ToolRegistrationError(f"Tool {valid_name!r} is already registered.")

        if not isinstance(description, str) or not description.strip():
            raise ToolRegistrationError(
                f"Description for tool {valid_name!r} must be a non-empty string."
            )

        if not isinstance(permission, PermissionLevel):
            raise ToolRegistrationError(
                f"Permission for tool {valid_name!r} must be a PermissionLevel."
            )

        if preview_func is not None and not callable(preview_func):
            raise ToolRegistrationError(
                f"Preview handler for tool {valid_name!r} must be callable or None."
            )

        if not callable(func):
            raise ToolRegistrationError(
                f"Handler for tool {valid_name!r} must be callable."
            )
        try:
            inspect.signature(func)
        except (TypeError, ValueError) as exc:
            raise ToolRegistrationError(
                f"Cannot inspect callable signature for tool {valid_name!r}: {exc}"
            ) from exc

        schema = _validate_parameters_schema(parameters)
        definition = ToolDefinition(
            name=valid_name,
            description=description.strip(),
            parameters=schema,
            func=func,
            permission=permission,
            preview_func=preview_func,
        )
        self._tools[valid_name] = definition
        self._validators[valid_name] = Draft7Validator(schema)
        return definition

    def has_tool(self, name: str) -> bool:
        """Return True if a tool with the given name is registered."""
        return name in self._tools

    def get(self, name: str) -> ToolDefinition | None:
        """Return the ToolDefinition for the given name, or None if unregistered."""
        return self._tools.get(name)

    def list_names(self) -> list[str]:
        """Return all registered tool names in registration order."""
        return list(self._tools.keys())

    def get_definitions(self) -> list[dict[str, Any]]:
        """Return OpenAI-compatible tool definitions for all registered tools."""
        return [definition.to_openai_tool() for definition in self._tools.values()]

    def execute(self, tool_call: ToolCall) -> ToolResult:
        """Validate and execute a registered tool requested by a ToolCall.

        Runtime failures (unknown tool, invalid arguments, handler exceptions)
        are returned as ToolResult(success=False, error=...) instead of crashing.
        """
        if not isinstance(tool_call, ToolCall):
            raise TypeError("tool_call must be a ToolCall instance.")

        definition = self._tools.get(tool_call.name)
        if definition is None:
            return ToolResult(
                tool_call_id=tool_call.id,
                tool_name=tool_call.name,
                success=False,
                error=f"Unknown tool: {tool_call.name!r}.",
            )

        if not isinstance(tool_call.arguments, dict):
            return ToolResult(
                tool_call_id=tool_call.id,
                tool_name=definition.name,
                success=False,
                error="Tool arguments must be a dict.",
            )

        # 第一道防线：按注册时的 JSON Schema 校验必填项、类型与约束
        validation_error = _format_validation_errors(
            self._validators[definition.name],
            tool_call.arguments,
        )
        if validation_error is not None:
            return ToolResult(
                tool_call_id=tool_call.id,
                tool_name=definition.name,
                success=False,
                error=(
                    f"Invalid arguments for tool {definition.name!r}: "
                    f"{validation_error}"
                ),
            )

        # 第二道防线：执行前用函数签名绑定检查，拦截多余参数或签名不匹配
        try:
            bound = inspect.signature(definition.func).bind(**tool_call.arguments)
        except TypeError as exc:
            return ToolResult(
                tool_call_id=tool_call.id,
                tool_name=definition.name,
                success=False,
                error=f"Argument binding failed for tool {definition.name!r}: {exc}",
            )

        # 第三道防线：参数合法后先生成预览（若配置），再进行人工权限审批
        preview_text: str | None = None
        if definition.preview_func is not None:
            try:
                preview_text = definition.preview_func(*bound.args, **bound.kwargs)
            except Exception as exc:
                return ToolResult(
                    tool_call_id=tool_call.id,
                    tool_name=definition.name,
                    success=False,
                    error=(
                        f"Tool {definition.name!r} preview failed "
                        f"({type(exc).__name__}): {exc}"
                    ),
                )

        decision = self.permission_manager.check(
            ApprovalRequest(
                tool_name=definition.name,
                arguments=copy.deepcopy(tool_call.arguments),
                permission=definition.permission,
                reason=definition.description,
                preview=preview_text,
            )
        )
        if not decision.approved:
            return ToolResult(
                tool_call_id=tool_call.id,
                tool_name=definition.name,
                success=False,
                error=decision.reason or f"Permission denied for tool {definition.name!r}.",
            )

        # 仅捕获 Exception（不吞掉 KeyboardInterrupt / SystemExit）
        try:
            output = definition.func(*bound.args, **bound.kwargs)
        except Exception as exc:
            return ToolResult(
                tool_call_id=tool_call.id,
                tool_name=definition.name,
                success=False,
                error=(
                    f"Tool {definition.name!r} execution failed "
                    f"({type(exc).__name__}): {exc}"
                ),
            )

        return ToolResult(
            tool_call_id=tool_call.id,
            tool_name=definition.name,
            success=True,
            output=output,
        )
