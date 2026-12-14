"""Offline unit tests for token estimation, Conversation compression, and ContextCompressor."""

from collections.abc import Mapping, Sequence
import json
from typing import Any

import httpx
import pytest

from tui_agent.agent import Agent
from tui_agent.config import APIConfig
from tui_agent.context import (
    CompressionResult,
    ContextCompressor,
    estimate_messages_tokens,
    estimate_text_tokens,
)
from tui_agent.conversation import Conversation
from tui_agent.llm import LLMClient
from tui_agent.tools import ToolRegistry


def _make_mock_client(handler: Any) -> LLMClient:
    return LLMClient(
        APIConfig(
            base_url="https://api.example.com/v1",
            api_key="sk-context-secret-1234",
            model="gpt-4o-mini",
        ),
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )


def test_token_estimation_for_latin_cjk_and_messages() -> None:
    assert estimate_text_tokens("") == 0
    assert estimate_text_tokens("abcd") == 1
    assert estimate_text_tokens("abcde") == 2
    assert estimate_text_tokens("你好世界") == 4

    messages = [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "你好"},
    ]
    assert estimate_messages_tokens(messages) > 8


def test_conversation_compression_merges_single_system_message_and_clears_summary() -> None:
    conv = Conversation(system_prompt="Be helpful.")
    conv.add_turn("Q1", "A1")
    conv.add_turn("Q2", "A2")
    conv.add_turn("Q3", "A3")

    compressed = conv.apply_compression("- Discussed Q1 and Q2.", keep_recent_turns=1)

    assert compressed == 2
    assert conv.turn_count == 1
    assert conv.summary == "- Discussed Q1 and Q2."
    messages = conv.to_messages(pending_user_input="Q4")
    # 摘要并入唯一一条 system 消息，避免部分 OpenAI 兼容网关拒绝多条 system 消息
    assert len([m for m in messages if m["role"] == "system"]) == 1
    assert "Be helpful." in messages[0]["content"]
    assert "[Earlier Conversation Summary]" in messages[0]["content"]
    assert "- Discussed Q1 and Q2." in messages[0]["content"]
    assert messages[1:] == [
        {"role": "user", "content": "Q3"},
        {"role": "assistant", "content": "A3"},
        {"role": "user", "content": "Q4"},
    ]

    # /clear 清空历史与摘要，但保留 system_prompt
    cleared = conv.clear()
    assert cleared == 1
    assert conv.summary is None
    assert conv.messages == [{"role": "system", "content": "Be helpful."}]


def test_conversation_compression_without_system_prompt() -> None:
    conv = Conversation(system_prompt=None)
    conv.add_turn("Q1", "A1")
    conv.add_turn("Q2", "A2")

    conv.apply_compression("Summary only.", keep_recent_turns=1)
    assert conv.messages[0] == {
        "role": "system",
        "content": "[Earlier Conversation Summary]\nSummary only.",
    }


def test_compressor_summarizes_older_turns_with_llm_and_reduces_tokens() -> None:
    captured_requests: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_requests.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "- User discussed file alpha.py and fixed bug #1.",
                        }
                    }
                ]
            },
        )

    conv = Conversation(system_prompt="System.")
    conv.add_turn("Explain alpha.py " + ("detail " * 40), "Detailed answer " + ("text " * 40))
    conv.add_turn("Fix bug #1 " + ("context " * 40), "Fixed bug #1 " + ("patch " * 40))
    conv.add_turn("Recent question", "Recent answer")

    compressor = ContextCompressor(max_tokens=50, keep_recent_turns=1)
    assert compressor.should_compress(conv) is True

    result = compressor.compress(conv, _make_mock_client(handler))

    assert result.compressed is True
    assert result.compressed_turns == 2
    assert result.used_fallback is False
    assert result.tokens_after < result.tokens_before
    assert conv.turn_count == 1
    assert conv.summary == "- User discussed file alpha.py and fixed bug #1."
    assert len(captured_requests) == 1
    assert "alpha.py" in captured_requests[0]["messages"][1]["content"]


def test_compressor_falls_back_locally_when_llm_summarization_fails() -> None:
    def failing_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="Internal Server Error")

    conv = Conversation(system_prompt=None)
    conv.add_turn("Old question 1", "Old answer 1")
    conv.add_turn("Old question 2", "Old answer 2")
    conv.add_turn("Latest question", "Latest answer")

    compressor = ContextCompressor(max_tokens=10, keep_recent_turns=1)
    result = compressor.compress(conv, _make_mock_client(failing_handler))

    assert result.compressed is True
    assert result.compressed_turns == 2
    assert result.used_fallback is True
    assert conv.turn_count == 1
    assert conv.summary is not None
    assert "Old question 1" in conv.summary


def test_compressor_skips_when_turns_within_keep_window() -> None:
    called = False

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return httpx.Response(200, json={})

    conv = Conversation()
    conv.add_turn("Only turn", "Only reply")
    compressor = ContextCompressor(max_tokens=1, keep_recent_turns=2)

    assert compressor.should_compress(conv) is False
    result = compressor.maybe_compress(conv, _make_mock_client(handler))
    assert result.compressed is False
    assert called is False


def test_agent_auto_compresses_before_llm_call_and_notifies_callback() -> None:
    captured_bodies: list[dict[str, Any]] = []
    call_index = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_index
        call_index += 1
        captured_bodies.append(json.loads(request.content.decode("utf-8")))
        if call_index == 1:
            # 第一次请求来自 ContextCompressor.compress()
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "- Earlier: user prefers concise Python.",
                            }
                        }
                    ]
                },
            )
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "Here is a concise Python answer.",
                        }
                    }
                ]
            },
        )

    conv = Conversation(system_prompt="You are helpful.")
    conv.add_turn("Long old turn 1 " + ("x" * 120), "Long reply 1 " + ("y" * 120))
    conv.add_turn("Long old turn 2 " + ("x" * 120), "Long reply 2 " + ("y" * 120))
    conv.add_turn("Recent turn", "Recent reply")

    events: list[CompressionResult] = []
    compressor = ContextCompressor(max_tokens=60, keep_recent_turns=1)
    agent = Agent(
        _make_mock_client(handler),
        ToolRegistry(),
        conv,
        compressor=compressor,
        on_context_compressed=events.append,
    )

    reply = agent.run("Next question")

    assert reply == "Here is a concise Python answer."
    assert len(events) == 1
    assert events[0].compressed is True
    assert events[0].compressed_turns == 2
    assert len(captured_bodies) == 2
    # 主对话请求携带压缩后的摘要与最近 1 轮 + 当前问题
    chat_messages = captured_bodies[1]["messages"]
    assert "user prefers concise Python" in chat_messages[0]["content"]
    assert conv.turn_count == 2  # 保留的 1 轮 + 新增的本轮


@pytest.mark.parametrize(
    ("max_tokens", "keep_recent"),
    [(0, 1), (-10, 1), (True, 1), (100, -1), (100, False)],
)
def test_compressor_rejects_invalid_configuration(
    max_tokens: Any,
    keep_recent: Any,
) -> None:
    with pytest.raises(ValueError):
        ContextCompressor(max_tokens=max_tokens, keep_recent_turns=keep_recent)
