"""Offline unit tests for ToolRegistry and ToolResult (in-memory functions only)."""

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from tui_agent.config import APIConfig
from tui_agent.llm import LLMClient, ToolCall
from tui_agent.tools import (
    ToolDefinition,
    ToolRegistrationError,
    ToolRegistry,
    ToolResult,
)


ADD_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "a": {"type": "integer", "description": "First integer"},
        "b": {"type": "integer", "description": "Second integer"},
    },
    "required": ["a", "b"],
    "additionalProperties": False,
}


def _add(a: int, b: int) -> int:
    return a + b


def _greet(name: str, excited: bool = False) -> str:
    suffix = "!" if excited else "."
    return f"Hello, {name}{suffix}"


def _divide(numerator: float, denominator: float) -> float:
    return numerator / denominator


def test_register_tool_and_query_registry() -> None:
    registry = ToolRegistry()

    definition = registry.register(
        name="add",
        description="Add two integers.",
        parameters=ADD_SCHEMA,
        func=_add,
    )

    assert isinstance(definition, ToolDefinition)
    assert registry.has_tool("add") is True
    assert registry.has_tool("missing") is False
    assert registry.get("add") == definition
    assert registry.get("missing") is None
    assert registry.list_names() == ["add"]


def test_duplicate_registration_raises_error() -> None:
    registry = ToolRegistry()
    registry.register("add", "Add two integers.", ADD_SCHEMA, _add)

    with pytest.raises(ToolRegistrationError, match="already registered"):
        registry.register("add", "Duplicate add.", ADD_SCHEMA, _add)


@pytest.mark.parametrize(
    ("name", "description", "parameters", "func"),
    [
        ("", "desc", ADD_SCHEMA, _add),
        ("   ", "desc", ADD_SCHEMA, _add),
        ("bad name", "desc", ADD_SCHEMA, _add),
        ("bad.name", "desc", ADD_SCHEMA, _add),
        ("add", "   ", ADD_SCHEMA, _add),
        ("add", "desc", ADD_SCHEMA, "not-callable"),
        ("add", "desc", "not-a-dict", _add),
        ("add", "desc", {"type": "array"}, _add),
        (
            "add",
            "desc",
            {"type": "object", "properties": {"a": {"type": "not_a_real_type"}}},
            _add,
        ),
    ],
)
def test_invalid_registration_raises_tool_registration_error(
    name: Any,
    description: Any,
    parameters: Any,
    func: Any,
) -> None:
    registry = ToolRegistry()

    with pytest.raises(ToolRegistrationError):
        registry.register(name, description, parameters, func)

    assert registry.list_names() == []


def test_get_definitions_returns_isolated_openai_schema_compatible_with_llm_client() -> None:
    registry = ToolRegistry()
    source_schema = {
        "type": "object",
        "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
        "required": ["a", "b"],
    }
    registry.register("add", "Add two integers.", source_schema, _add)

    # 注册后修改原始 dict 或导出的定义，均不应污染注册表内部 Schema
    source_schema["required"].append("mutated")
    definitions = registry.get_definitions()
    assert definitions == [
        {
            "type": "function",
            "function": {
                "name": "add",
                "description": "Add two integers.",
                "parameters": {
                    "type": "object",
                    "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
                    "required": ["a", "b"],
                },
            },
        }
    ]
    definitions[0]["function"]["parameters"]["required"].append("tampered")
    assert registry.get_definitions()[0]["function"]["parameters"]["required"] == ["a", "b"]

    # 验证导出的定义可直接被 LLMClient.complete(..., tools=...) 接受并发送
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": "ok"}}]},
        )

    client = LLMClient(
        APIConfig(base_url="https://api.example.com/v1", api_key="sk-test-12345678", model="m"),
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    client.complete([{"role": "user", "content": "hi"}], tools=registry.get_definitions())
    assert captured["body"]["tools"] == registry.get_definitions()


def test_execute_registered_tool_succeeds() -> None:
    registry = ToolRegistry()
    registry.register("add", "Add two integers.", ADD_SCHEMA, _add)
    registry.register(
        "greet",
        "Build a greeting message.",
        {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "excited": {"type": "boolean"},
            },
            "required": ["name"],
            "additionalProperties": False,
        },
        _greet,
    )

    add_result = registry.execute(
        ToolCall(id="call_1", name="add", arguments={"a": 3, "b": 4})
    )
    greet_default = registry.execute(
        ToolCall(id="call_2", name="greet", arguments={"name": "Alice"})
    )
    greet_excited = registry.execute(
        ToolCall(id="call_3", name="greet", arguments={"name": "Bob", "excited": True})
    )

    assert add_result == ToolResult(
        tool_call_id="call_1",
        tool_name="add",
        success=True,
        output=7,
        error=None,
    )
    assert greet_default.success is True
    assert greet_default.output == "Hello, Alice."
    assert greet_excited.success is True
    assert greet_excited.output == "Hello, Bob!"


def test_execute_unregistered_tool_returns_error_without_calling_anything() -> None:
    called = False

    def spy_add(a: int, b: int) -> int:
        nonlocal called
        called = True
        return a + b

    registry = ToolRegistry()
    registry.register("add", "Add two integers.", ADD_SCHEMA, spy_add)

    result = registry.execute(
        ToolCall(id="call_unknown", name="delete_all", arguments={})
    )

    assert result.success is False
    assert result.tool_call_id == "call_unknown"
    assert result.tool_name == "delete_all"
    assert result.output is None
    assert result.error is not None
    assert "Unknown tool" in result.error
    assert called is False


def test_execute_missing_required_argument_fails_without_calling_function() -> None:
    called = False

    def spy_add(a: int, b: int) -> int:
        nonlocal called
        called = True
        return a + b

    registry = ToolRegistry()
    registry.register("add", "Add two integers.", ADD_SCHEMA, spy_add)

    result = registry.execute(ToolCall(id="call_missing", name="add", arguments={"a": 1}))

    assert result.success is False
    assert result.error is not None
    assert "Invalid arguments" in result.error
    assert "'b'" in result.error
    assert called is False


@pytest.mark.parametrize(
    "bad_args",
    [
        {"a": "1", "b": 2},
        # JSON Schema 严格区分 boolean 与 integer，不能把 True 误当成 int
        {"a": True, "b": 2},
        {"a": 1.5, "b": 2},
        {"a": 1, "b": 2, "extra": 99},
    ],
)
def test_execute_wrong_argument_types_or_extra_fields_does_not_call_function(
    bad_args: dict[str, Any],
) -> None:
    called = False

    def spy_add(a: int, b: int) -> int:
        nonlocal called
        called = True
        return a + b

    registry = ToolRegistry()
    registry.register("add", "Add two integers.", ADD_SCHEMA, spy_add)

    result = registry.execute(ToolCall(id="call_bad_type", name="add", arguments=bad_args))

    assert result.success is False
    assert result.error is not None
    assert "Invalid arguments" in result.error
    assert called is False


def test_execute_signature_binding_blocks_extra_kwargs_when_schema_is_permissive() -> None:
    called = False

    def spy_add(a: int, b: int) -> int:
        nonlocal called
        called = True
        return a + b

    # 模拟未设置 additionalProperties: false 的宽松 Schema，验证 inspect 兜底拦截
    permissive_schema = {
        "type": "object",
        "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
        "required": ["a", "b"],
    }
    registry = ToolRegistry()
    registry.register("add", "Add two integers.", permissive_schema, spy_add)

    result = registry.execute(
        ToolCall(id="call_extra", name="add", arguments={"a": 1, "b": 2, "unexpected": 3})
    )

    assert result.success is False
    assert result.error is not None
    assert "Argument binding failed" in result.error
    assert called is False


def test_execute_catches_tool_function_exception() -> None:
    registry = ToolRegistry()
    registry.register(
        "divide",
        "Divide numerator by denominator.",
        {
            "type": "object",
            "properties": {
                "numerator": {"type": "number"},
                "denominator": {"type": "number"},
            },
            "required": ["numerator", "denominator"],
            "additionalProperties": False,
        },
        _divide,
    )

    result = registry.execute(
        ToolCall(id="call_div0", name="divide", arguments={"numerator": 10, "denominator": 0})
    )

    assert result.success is False
    assert result.output is None
    assert result.error is not None
    assert "ZeroDivisionError" in result.error
    assert "divide" in result.error


def test_tool_result_formatting_and_to_message() -> None:
    success_result = ToolResult(
        tool_call_id="call_ok",
        tool_name="resolve",
        success=True,
        output={"path": Path("README.md"), "count": 2},
    )
    error_result = ToolResult(
        tool_call_id="call_err",
        tool_name="divide",
        success=False,
        error="division by zero",
    )

    success_payload = json.loads(success_result.format_content())
    error_payload = json.loads(error_result.format_content())

    assert success_payload == {"ok": True, "result": {"path": "README.md", "count": 2}}
    assert error_payload == {"ok": False, "error": "division by zero"}

    tool_message = success_result.to_message()
    assert tool_message == {
        "role": "tool",
        "tool_call_id": "call_ok",
        "name": "resolve",
        "content": success_result.format_content(),
    }

    # 验证 to_message() 产出的消息可直接被 LLMClient.complete() 校验通过
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": "Done"}}]},
        )

    client = LLMClient(
        APIConfig(base_url="https://api.example.com/v1", api_key="sk-test-12345678", model="m"),
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    client.complete([{"role": "user", "content": "check"}, tool_message])
    assert captured["body"]["messages"][1] == tool_message


def test_execute_validates_tool_call_type_and_arguments_type() -> None:
    registry = ToolRegistry()
    registry.register("add", "Add two integers.", ADD_SCHEMA, _add)

    with pytest.raises(TypeError, match="ToolCall"):
        registry.execute({"id": "1", "name": "add", "arguments": {}})  # type: ignore[arg-type]

    bad_args_call = ToolCall(id="call_non_dict", name="add", arguments="not-a-dict")  # type: ignore[arg-type]
    result = registry.execute(bad_args_call)
    assert result.success is False
    assert result.error == "Tool arguments must be a dict."
