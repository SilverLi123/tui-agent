"""Offline unit tests for the multi-round Agent Loop."""

from collections.abc import Mapping, Sequence
import copy
import json
from typing import Any

import httpx
import pytest

from tui_agent.agent import (
    Agent,
    AgentError,
    AgentMaxIterationsError,
    DEFAULT_MAX_TOOL_ROUNDS,
)
from tui_agent.config import APIConfig
from tui_agent.conversation import Conversation
from tui_agent.llm import LLMClient, LLMError, LLMResponse, ToolCall
from tui_agent.tools import ToolRegistry


class FakeLLMClient:
    """Deterministic offline fake implementing LLMClient.complete()."""

    def __init__(self, outcomes: Sequence[LLMResponse | BaseException]) -> None:
        self._outcomes = iter(outcomes)
        self.calls: list[dict[str, Any]] = []

    def complete(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
    ) -> LLMResponse:
        # 深拷贝记录每次调用入参，避免后续追加消息影响历史快照断言
        self.calls.append(
            {
                "messages": copy.deepcopy(list(messages)),
                "tools": copy.deepcopy(list(tools)) if tools is not None else None,
            }
        )
        outcome = next(self._outcomes)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


def _make_registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(
        name="add",
        description="Add two integers.",
        parameters={
            "type": "object",
            "properties": {
                "a": {"type": "integer"},
                "b": {"type": "integer"},
            },
            "required": ["a", "b"],
            "additionalProperties": False,
        },
        func=lambda a, b: a + b,
    )
    registry.register(
        name="multiply",
        description="Multiply two integers.",
        parameters={
            "type": "object",
            "properties": {
                "x": {"type": "integer"},
                "y": {"type": "integer"},
            },
            "required": ["x", "y"],
            "additionalProperties": False,
        },
        func=lambda x, y: x * y,
    )
    registry.register(
        name="divide",
        description="Divide numerator by denominator.",
        parameters={
            "type": "object",
            "properties": {
                "numerator": {"type": "number"},
                "denominator": {"type": "number"},
            },
            "required": ["numerator", "denominator"],
            "additionalProperties": False,
        },
        func=lambda numerator, denominator: numerator / denominator,
    )
    return registry


def test_agent_returns_plain_text_directly_and_saves_turn() -> None:
    client = FakeLLMClient([LLMResponse(content="Hello there!", finish_reason="stop")])
    registry = _make_registry()
    conversation = Conversation(system_prompt="Be concise.")
    agent = Agent(client, registry, conversation)  # type: ignore[arg-type]

    reply = agent.run("Hi")

    assert reply == "Hello there!"
    assert len(client.calls) == 1
    assert client.calls[0]["tools"] == registry.get_definitions()
    assert conversation.turn_count == 1
    assert conversation.messages == [
        {"role": "system", "content": "Be concise."},
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello there!"},
    ]


def test_agent_single_tool_call_then_final_reply() -> None:
    client = FakeLLMClient(
        [
            LLMResponse(
                content=None,
                tool_calls=(ToolCall(id="call_add_1", name="add", arguments={"a": 2, "b": 3}),),
                finish_reason="tool_calls",
            ),
            LLMResponse(content="2 + 3 = 5.", finish_reason="stop"),
        ]
    )
    registry = _make_registry()
    conversation = Conversation(system_prompt="Use tools when needed.")
    agent = Agent(client, registry, conversation)  # type: ignore[arg-type]

    reply = agent.run("What is 2 + 3?")

    assert reply == "2 + 3 = 5."
    assert len(client.calls) == 2

    second_messages = client.calls[1]["messages"]
    assert second_messages == [
        {"role": "system", "content": "Use tools when needed."},
        {"role": "user", "content": "What is 2 + 3?"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_add_1",
                    "type": "function",
                    "function": {"name": "add", "arguments": '{"a": 2, "b": 3}'},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_add_1",
            "name": "add",
            "content": '{"ok": true, "result": 5}',
        },
    ]

    # 临时工具调用历史不持久化，Conversation 仅保存最终 user/assistant 轮次
    assert conversation.turn_count == 1
    assert conversation.messages == [
        {"role": "system", "content": "Use tools when needed."},
        {"role": "user", "content": "What is 2 + 3?"},
        {"role": "assistant", "content": "2 + 3 = 5."},
    ]


def test_agent_multiple_tool_calls_in_one_turn_and_id_correlation() -> None:
    execution_order: list[str] = []
    registry = ToolRegistry()
    registry.register(
        "add",
        "Add two integers.",
        {
            "type": "object",
            "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
            "required": ["a", "b"],
            "additionalProperties": False,
        },
        func=lambda a, b: (execution_order.append(f"add({a},{b})"), a + b)[1],
    )

    client = FakeLLMClient(
        [
            LLMResponse(
                content="Calculating both sums.",
                tool_calls=(
                    ToolCall(id="call_first", name="add", arguments={"a": 1, "b": 2}),
                    ToolCall(id="call_second", name="add", arguments={"a": 10, "b": 20}),
                ),
                finish_reason="tool_calls",
            ),
            LLMResponse(content="Results are 3 and 30.", finish_reason="stop"),
        ]
    )
    conversation = Conversation(system_prompt=None)
    agent = Agent(client, registry, conversation)  # type: ignore[arg-type]

    reply = agent.run("Compute 1+2 and 10+20")

    assert reply == "Results are 3 and 30."
    # 同一轮两个工具全部执行完后，才发起第 2 次模型请求
    assert execution_order == ["add(1,2)", "add(10,20)"]
    assert len(client.calls) == 2

    second_messages = client.calls[1]["messages"]
    assert second_messages[1] == {
        "role": "assistant",
        "content": "Calculating both sums.",
        "tool_calls": [
            {
                "id": "call_first",
                "type": "function",
                "function": {"name": "add", "arguments": '{"a": 1, "b": 2}'},
            },
            {
                "id": "call_second",
                "type": "function",
                "function": {"name": "add", "arguments": '{"a": 10, "b": 20}'},
            },
        ],
    }
    assert second_messages[2] == {
        "role": "tool",
        "tool_call_id": "call_first",
        "name": "add",
        "content": '{"ok": true, "result": 3}',
    }
    assert second_messages[3] == {
        "role": "tool",
        "tool_call_id": "call_second",
        "name": "add",
        "content": '{"ok": true, "result": 30}',
    }


def test_agent_passes_tool_failures_back_to_model_for_recovery() -> None:
    client = FakeLLMClient(
        [
            LLMResponse(
                content=None,
                tool_calls=(
                    ToolCall(id="call_unknown", name="nope", arguments={}),
                    ToolCall(
                        id="call_div0",
                        name="divide",
                        arguments={"numerator": 5, "denominator": 0},
                    ),
                ),
                finish_reason="tool_calls",
            ),
            LLMResponse(
                content="Those calls failed because 'nope' is unknown and division by zero is invalid.",
                finish_reason="stop",
            ),
        ]
    )
    registry = _make_registry()
    conversation = Conversation(system_prompt=None)
    agent = Agent(client, registry, conversation)  # type: ignore[arg-type]

    reply = agent.run("Try invalid tools")

    assert "division by zero" in reply
    tool_msg_1 = client.calls[1]["messages"][2]
    tool_msg_2 = client.calls[1]["messages"][3]

    assert tool_msg_1["role"] == "tool"
    assert tool_msg_1["tool_call_id"] == "call_unknown"
    payload_1 = json.loads(tool_msg_1["content"])
    assert payload_1["ok"] is False
    assert "Unknown tool" in payload_1["error"]

    assert tool_msg_2["role"] == "tool"
    assert tool_msg_2["tool_call_id"] == "call_div0"
    payload_2 = json.loads(tool_msg_2["content"])
    assert payload_2["ok"] is False
    assert "ZeroDivisionError" in payload_2["error"]

    assert conversation.turn_count == 1


def test_agent_consecutive_multi_round_tool_calls() -> None:
    client = FakeLLMClient(
        [
            LLMResponse(
                content=None,
                tool_calls=(ToolCall(id="call_r1", name="add", arguments={"a": 3, "b": 4}),),
                finish_reason="tool_calls",
            ),
            LLMResponse(
                content=None,
                tool_calls=(
                    ToolCall(id="call_r2", name="multiply", arguments={"x": 7, "y": 6}),
                ),
                finish_reason="tool_calls",
            ),
            LLMResponse(content="(3 + 4) * 6 = 42.", finish_reason="stop"),
        ]
    )
    registry = _make_registry()
    conversation = Conversation(system_prompt=None)
    agent = Agent(client, registry, conversation)  # type: ignore[arg-type]

    reply = agent.run("Calculate (3 + 4) * 6")

    assert reply == "(3 + 4) * 6 = 42."
    assert len(client.calls) == 3

    third_messages = client.calls[2]["messages"]
    assert [msg["role"] for msg in third_messages] == [
        "user",
        "assistant",
        "tool",
        "assistant",
        "tool",
    ]
    assert third_messages[2]["tool_call_id"] == "call_r1"
    assert json.loads(third_messages[2]["content"]) == {"ok": True, "result": 7}
    assert third_messages[4]["tool_call_id"] == "call_r2"
    assert json.loads(third_messages[4]["content"]) == {"ok": True, "result": 42}
    assert conversation.turn_count == 1


def test_agent_exceeding_max_tool_rounds_raises_and_preserves_conversation() -> None:
    executed_count = 0
    registry = ToolRegistry()
    registry.register(
        "ping",
        "Return pong.",
        {"type": "object", "properties": {}, "additionalProperties": False},
        func=lambda: (executed_count_inc()),
    )

    def executed_count_inc() -> str:
        nonlocal executed_count
        executed_count += 1
        return "pong"

    # max_tool_rounds=2 时允许执行 2 轮工具调用，第 3 次模型仍要求调工具则终止且不执行第 3 批
    looping_response = LLMResponse(
        content=None,
        tool_calls=(ToolCall(id="call_loop", name="ping", arguments={}),),
        finish_reason="tool_calls",
    )
    client = FakeLLMClient([looping_response, looping_response, looping_response])
    conversation = Conversation(system_prompt="Stay brief.")
    agent = Agent(client, registry, conversation, max_tool_rounds=2)  # type: ignore[arg-type]

    with pytest.raises(AgentMaxIterationsError, match="2"):
        agent.run("Keep calling ping")

    assert executed_count == 2
    assert len(client.calls) == 3
    assert conversation.turn_count == 0
    assert conversation.messages == [{"role": "system", "content": "Stay brief."}]


def test_agent_default_max_tool_rounds_is_five() -> None:
    looping_response = LLMResponse(
        content=None,
        tool_calls=(ToolCall(id="call_add", name="add", arguments={"a": 1, "b": 1}),),
        finish_reason="tool_calls",
    )
    client = FakeLLMClient([looping_response] * (DEFAULT_MAX_TOOL_ROUNDS + 1))
    registry = _make_registry()
    conversation = Conversation(system_prompt=None)
    agent = Agent(client, registry, conversation)  # type: ignore[arg-type]

    assert agent.max_tool_rounds == 5
    with pytest.raises(AgentMaxIterationsError, match="5"):
        agent.run("Infinite loop")

    assert len(client.calls) == 6
    assert conversation.turn_count == 0


def test_agent_llm_failure_does_not_pollute_conversation() -> None:
    registry = _make_registry()
    conversation = Conversation(system_prompt="Keep state clean.")
    conversation.add_turn("Previous Q", "Previous A")
    before = conversation.messages

    # 场景 1：首轮调用模型直接失败
    client_first_fail = FakeLLMClient([LLMError("Network down")])
    agent_1 = Agent(client_first_fail, registry, conversation)  # type: ignore[arg-type]
    with pytest.raises(LLMError, match="Network down"):
        agent_1.run("Will fail immediately")
    assert conversation.messages == before

    # 场景 2：工具调用完成后，第 2 次模型请求失败
    client_second_fail = FakeLLMClient(
        [
            LLMResponse(
                content=None,
                tool_calls=(ToolCall(id="call_1", name="add", arguments={"a": 1, "b": 2}),),
                finish_reason="tool_calls",
            ),
            LLMError("Upstream 500"),
        ]
    )
    agent_2 = Agent(client_second_fail, registry, conversation)  # type: ignore[arg-type]
    with pytest.raises(LLMError, match="Upstream 500"):
        agent_2.run("Will fail on second call")
    assert conversation.messages == before
    assert conversation.turn_count == 1


@pytest.mark.parametrize("bad_rounds", [0, -1, True, False, 1.5])
def test_agent_rejects_invalid_max_tool_rounds(bad_rounds: Any) -> None:
    with pytest.raises(ValueError, match="max_tool_rounds"):
        Agent(
            FakeLLMClient([]),  # type: ignore[arg-type]
            _make_registry(),
            Conversation(),
            max_tool_rounds=bad_rounds,
        )


def test_agent_rejects_empty_response_without_polluting_conversation() -> None:
    client = FakeLLMClient([LLMResponse(content=None, tool_calls=())])
    conversation = Conversation(system_prompt=None)
    agent = Agent(client, _make_registry(), conversation)  # type: ignore[arg-type]

    with pytest.raises(AgentError, match="neither tool_calls nor text content"):
        agent.run("Hello")

    assert conversation.turn_count == 0


def test_agent_integrates_with_real_llm_client_over_mock_transport() -> None:
    captured_bodies: list[dict[str, Any]] = []
    call_index = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_index
        call_index += 1
        captured_bodies.append(json.loads(request.content.decode("utf-8")))
        if call_index == 1:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "call_wire_1",
                                        "type": "function",
                                        "function": {
                                            "name": "add",
                                            "arguments": '{"a": 8, "b": 9}',
                                        },
                                    }
                                ],
                            },
                            "finish_reason": "tool_calls",
                        }
                    ]
                },
            )
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "The sum is 17."},
                        "finish_reason": "stop",
                    }
                ]
            },
        )

    client = LLMClient(
        APIConfig(base_url="https://api.example.com/v1", api_key="sk-test-12345678", model="m"),
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    registry = _make_registry()
    conversation = Conversation(system_prompt="You are a calculator.")
    agent = Agent(client, registry, conversation)

    reply = agent.run("8 + 9?")

    assert reply == "The sum is 17."
    assert len(captured_bodies) == 2
    assert captured_bodies[0]["tools"] == registry.get_definitions()
    assert captured_bodies[1]["messages"][-1] == {
        "role": "tool",
        "tool_call_id": "call_wire_1",
        "name": "add",
        "content": '{"ok": true, "result": 17}',
    }
    assert conversation.turn_count == 1


def test_agent_invokes_tool_observation_callbacks_in_order() -> None:
    events: list[str] = []
    client = FakeLLMClient(
        [
            LLMResponse(
                content=None,
                tool_calls=(
                    ToolCall(id="c1", name="add", arguments={"a": 2, "b": 5}),
                    ToolCall(id="c2", name="missing", arguments={}),
                ),
                finish_reason="tool_calls",
            ),
            LLMResponse(content="Done.", finish_reason="stop"),
        ]
    )
    registry = _make_registry()
    conversation = Conversation(system_prompt=None)
    agent = Agent(
        client,  # type: ignore[arg-type]
        registry,
        conversation,
        on_tool_call=lambda tc: events.append(f"call:{tc.name}"),
        on_tool_result=lambda res: events.append(f"result:{res.tool_name}:{res.success}"),
    )

    reply = agent.run("Test callbacks")

    assert reply == "Done."
    assert events == [
        "call:add",
        "result:add:True",
        "call:missing",
        "result:missing:False",
    ]
