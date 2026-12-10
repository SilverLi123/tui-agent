"""Offline unit tests for the Rich TUI and multi-turn chat flow."""

from io import StringIO
import json
from typing import Any

import httpx
import pytest
from rich.console import Console

from tui_agent.config import APIConfig, ConfigError
from tui_agent.conversation import Conversation
from tui_agent.llm import LLMClient
from tui_agent.tui import ChatTUI, main


def _make_config(
    *,
    base_url: str = "https://api.example.com/v1",
    api_key: str = "sk-tui-secret-12345678",
    model: str = "gpt-4o-mini",
) -> APIConfig:
    return APIConfig(base_url=base_url, api_key=api_key, model=model)


def _make_mock_client(
    handler: Any,
    *,
    config: APIConfig | None = None,
) -> LLMClient:
    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    return LLMClient(config or _make_config(), http_client=http_client)


def _make_console() -> tuple[Console, StringIO]:
    buffer = StringIO()
    console = Console(file=buffer, force_terminal=False, width=100)
    return console, buffer


def _make_input_sequence(events: list[str | BaseException]) -> Any:
    iterator = iter(events)

    def fake_input(_prompt: str) -> str:
        event = next(iterator)
        if isinstance(event, BaseException):
            raise event
        return event

    return fake_input


def test_multi_turn_chat_sends_full_history_and_masks_secret() -> None:
    sent_payloads: list[dict[str, Any]] = []
    replies = iter(["First reply", "Second reply"])
    secret = "sk-tui-secret-99887766"

    def handler(request: httpx.Request) -> httpx.Response:
        sent_payloads.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": next(replies)}}]},
        )

    console, buffer = _make_console()
    client = _make_mock_client(handler, config=_make_config(api_key=secret))
    conversation = Conversation(system_prompt="Be brief.")
    tui = ChatTUI(
        client,
        conversation,
        console=console,
        input_func=_make_input_sequence(["Hello", "Follow up", "/exit"]),
    )

    exit_code = tui.run()
    output = buffer.getvalue()

    assert exit_code == 0
    assert len(sent_payloads) == 2
    assert sent_payloads[0]["messages"] == [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Hello"},
    ]
    assert sent_payloads[1]["messages"] == [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "First reply"},
        {"role": "user", "content": "Follow up"},
    ]
    assert "TUI Agent" in output
    assert "Assistant" in output
    assert "First reply" in output
    assert "Second reply" in output
    assert "Goodbye!" in output
    assert secret not in output


def test_help_unknown_and_empty_inputs_do_not_call_llm() -> None:
    call_count = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        return httpx.Response(200, json={})

    console, buffer = _make_console()
    tui = ChatTUI(
        _make_mock_client(handler),
        console=console,
        input_func=_make_input_sequence(["", "   ", "/help", "/unknown", "/exit"]),
    )

    exit_code = tui.run()
    output = buffer.getvalue()

    assert exit_code == 0
    assert call_count == 0
    assert "Available Commands" in output
    assert "/clear" in output
    assert "Unknown command: /unknown" in output


def test_clear_command_resets_history_but_keeps_system_prompt() -> None:
    sent_payloads: list[dict[str, Any]] = []
    replies = iter(["Old reply", "Fresh reply"])

    def handler(request: httpx.Request) -> httpx.Response:
        sent_payloads.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": next(replies)}}]},
        )

    console, buffer = _make_console()
    conversation = Conversation(system_prompt="System stays.")
    tui = ChatTUI(
        _make_mock_client(handler),
        conversation,
        console=console,
        input_func=_make_input_sequence(["Old question", "/clear", "New question", "/exit"]),
    )

    exit_code = tui.run()
    output = buffer.getvalue()

    assert exit_code == 0
    assert "1 turn(s) removed" in output
    assert sent_payloads[1]["messages"] == [
        {"role": "system", "content": "System stays."},
        {"role": "user", "content": "New question"},
    ]


def test_ctrl_c_during_input_and_eof_exit_gracefully() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        raise AssertionError("LLM should not be called")

    console, buffer = _make_console()
    tui = ChatTUI(
        _make_mock_client(handler),
        console=console,
        input_func=_make_input_sequence([KeyboardInterrupt(), EOFError()]),
    )

    exit_code = tui.run()
    output = buffer.getvalue()

    assert exit_code == 0
    assert "Input cancelled" in output
    assert "Goodbye!" in output


def test_ctrl_c_during_llm_request_does_not_pollute_history() -> None:
    sent_payloads: list[dict[str, Any]] = []
    call_index = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_index
        call_index += 1
        sent_payloads.append(json.loads(request.content.decode("utf-8")))
        if call_index == 1:
            raise KeyboardInterrupt()
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": "Recovered"}}]},
        )

    console, buffer = _make_console()
    conversation = Conversation(system_prompt="Be concise.")
    tui = ChatTUI(
        _make_mock_client(handler),
        conversation,
        console=console,
        input_func=_make_input_sequence(["Interrupted prompt", "Next prompt", "/exit"]),
    )

    exit_code = tui.run()
    output = buffer.getvalue()

    assert exit_code == 0
    assert "Request cancelled" in output
    assert "Recovered" in output
    assert sent_payloads[1]["messages"] == [
        {"role": "system", "content": "Be concise."},
        {"role": "user", "content": "Next prompt"},
    ]


def test_llm_error_renders_error_panel_and_does_not_pollute_history() -> None:
    sent_payloads: list[dict[str, Any]] = []
    call_index = 0
    secret = "sk-error-secret-abcdef12"

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_index
        call_index += 1
        sent_payloads.append(json.loads(request.content.decode("utf-8")))
        if call_index == 1:
            return httpx.Response(
                401,
                json={"error": {"message": f"Invalid key [401]: {secret}"}},
            )
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": "Now working"}}]},
        )

    console, buffer = _make_console()
    conversation = Conversation(system_prompt="Stay helpful.")
    tui = ChatTUI(
        _make_mock_client(handler, config=_make_config(api_key=secret)),
        conversation,
        console=console,
        input_func=_make_input_sequence(["Failed prompt", "Valid prompt", "/exit"]),
    )

    exit_code = tui.run()
    output = buffer.getvalue()

    assert exit_code == 0
    assert "Error" in output
    assert "authentication failed" in output.lower()
    assert secret not in output
    assert "Now working" in output
    # 失败的第一条消息不能残留在第二轮请求的上下文中
    assert sent_payloads[1]["messages"] == [
        {"role": "system", "content": "Stay helpful."},
        {"role": "user", "content": "Valid prompt"},
    ]


def test_main_returns_error_code_on_config_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_load_config() -> APIConfig:
        raise ConfigError("BASE_URL is missing or empty.")

    monkeypatch.setattr("tui_agent.tui.load_config", fake_load_config)
    console, buffer = _make_console()

    exit_code = main([], console=console)
    output = buffer.getvalue()

    assert exit_code == 1
    assert "Configuration Error" in output
    assert "BASE_URL is missing or empty." in output


def test_main_passes_custom_system_prompt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    monkeypatch.setattr("tui_agent.tui.load_config", lambda: _make_config())

    def fake_run(self: ChatTUI) -> int:
        captured["system_prompt"] = self.conversation.system_prompt
        captured["model"] = self.client.config.model
        return 0

    monkeypatch.setattr(ChatTUI, "run", fake_run)
    console, _ = _make_console()

    exit_code = main(["--system", "You are a Python tutor."], console=console)

    assert exit_code == 0
    assert captured["system_prompt"] == "You are a Python tutor."
    assert captured["model"] == "gpt-4o-mini"
