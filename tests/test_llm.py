"""Unit tests for the OpenAI-compatible LLM client (fully offline with MockTransport)."""

import json
from typing import Any

import httpx
import pytest

from tui_agent.config import APIConfig
from tui_agent.llm import (
    LLMAuthError,
    LLMClient,
    LLMError,
    LLMModelNotFoundError,
    LLMTimeoutError,
)


def _make_config(
    *,
    base_url: str = "https://api.example.com/v1",
    api_key: str = "sk-test-secret-12345678",
    model: str = "gpt-4o-mini",
) -> APIConfig:
    return APIConfig(base_url=base_url, api_key=api_key, model=model)


def _make_mock_client(
    handler: Any,
    *,
    config: APIConfig | None = None,
    timeout: float = 10.0,
) -> LLMClient:
    transport = httpx.MockTransport(handler)
    http_client = httpx.Client(transport=transport)
    return LLMClient(
        config or _make_config(),
        timeout=timeout,
        http_client=http_client,
    )


def test_chat_sends_openai_compatible_request_and_returns_reply() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["method"] = request.method
        captured["url"] = str(request.url)
        captured["authorization"] = request.headers.get("Authorization")
        captured["content_type"] = request.headers.get("Content-Type")
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-test-001",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Hello from mock LLM!"},
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    messages = [
        {"role": "system", "content": "You are a concise assistant."},
        {"role": "user", "content": "Say hello."},
    ]
    client = _make_mock_client(handler)

    reply = client.chat(messages)

    assert reply == "Hello from mock LLM!"
    assert captured["method"] == "POST"
    assert captured["url"] == "https://api.example.com/v1/chat/completions"
    assert captured["authorization"] == "Bearer sk-test-secret-12345678"
    assert captured["content_type"] == "application/json"
    assert captured["body"] == {
        "model": "gpt-4o-mini",
        "messages": messages,
    }


def test_endpoint_strips_trailing_slash() -> None:
    config = _make_config(base_url="https://api.example.com/v1///")
    client = LLMClient(config)

    assert client.endpoint == "https://api.example.com/v1/chat/completions"


def test_chat_timeout_raises_llm_timeout_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("Timed out while waiting for response", request=request)

    client = _make_mock_client(handler, timeout=5.0)

    with pytest.raises(LLMTimeoutError) as exc_info:
        client.chat([{"role": "user", "content": "Hello"}])

    assert "timed out" in str(exc_info.value).lower()
    assert "5.0s" in str(exc_info.value)


def test_chat_network_error_raises_llm_error_without_leaking_key() -> None:
    secret = "sk-network-secret-99887766"

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(f"Connection refused for {secret}", request=request)

    client = _make_mock_client(handler, config=_make_config(api_key=secret))

    with pytest.raises(LLMError) as exc_info:
        client.chat([{"role": "user", "content": "Hello"}])

    message = str(exc_info.value)
    assert "Network error" in message
    assert secret not in message
    assert "sk-***7766" in message


@pytest.mark.parametrize("status_code", [401, 403])
def test_chat_auth_error_does_not_leak_key(status_code: int) -> None:
    secret = "sk-invalid-secret-abcdef12"

    def handler(_request: httpx.Request) -> httpx.Response:
        # 模拟某些兼容网关把原始 key 反射到错误消息中，验证客户端会自动脱敏
        return httpx.Response(
            status_code,
            json={"error": {"message": f"Incorrect API key provided: {secret}"}},
        )

    client = _make_mock_client(handler, config=_make_config(api_key=secret))

    with pytest.raises(LLMAuthError) as exc_info:
        client.chat([{"role": "user", "content": "Hello"}])

    message = str(exc_info.value)
    assert exc_info.value.status_code == status_code
    assert "authentication failed" in message.lower()
    assert secret not in message
    assert "sk-***ef12" in message


def test_chat_model_not_found_404() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            404,
            json={"error": {"message": "The model 'unknown-model' does not exist"}},
        )

    client = _make_mock_client(handler, config=_make_config(model="unknown-model"))

    with pytest.raises(LLMModelNotFoundError) as exc_info:
        client.chat([{"role": "user", "content": "Hello"}])

    message = str(exc_info.value)
    assert exc_info.value.status_code == 404
    assert "unknown-model" in message
    assert "does not exist" in message


@pytest.mark.parametrize(
    ("status_code", "response_kwargs", "expected_snippet"),
    [
        (429, {"json": {"error": {"message": "Rate limit reached"}}}, "429"),
        (500, {"text": "Internal Server Error"}, "500"),
    ],
)
def test_chat_rate_limit_and_server_errors(
    status_code: int,
    response_kwargs: dict[str, Any],
    expected_snippet: str,
) -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code, **response_kwargs)

    client = _make_mock_client(handler)

    with pytest.raises(LLMError) as exc_info:
        client.chat([{"role": "user", "content": "Hello"}])

    assert exc_info.value.status_code == status_code
    assert expected_snippet in str(exc_info.value)


def test_chat_invalid_json_response() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="<html>not json</html>")

    client = _make_mock_client(handler)

    with pytest.raises(LLMError, match="valid JSON"):
        client.chat([{"role": "user", "content": "Hello"}])


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"choices": []},
        {"choices": [{}]},
        {"choices": [{"message": {}}]},
        {"choices": [{"message": {"role": "assistant", "content": None}}]},
    ],
)
def test_chat_malformed_response_payload(payload: dict[str, Any]) -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=payload)

    client = _make_mock_client(handler)

    with pytest.raises(LLMError):
        client.chat([{"role": "user", "content": "Hello"}])


@pytest.mark.parametrize(
    "bad_messages",
    [
        [],
        "not a list",
        [{"content": "missing role"}],
        [{"role": "   ", "content": "blank role"}],
        [{"role": "user", "content": 123}],
        ["not a dict"],
    ],
)
def test_chat_invalid_messages_raises_value_error_before_network(bad_messages: Any) -> None:
    called = False

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return httpx.Response(200, json={})

    client = _make_mock_client(handler)

    with pytest.raises(ValueError):
        client.chat(bad_messages)

    assert called is False


@pytest.mark.parametrize("bad_timeout", [0, -1.5])
def test_client_rejects_non_positive_timeout(bad_timeout: float) -> None:
    with pytest.raises(ValueError, match="timeout"):
        LLMClient(_make_config(), timeout=bad_timeout)


def test_client_repr_masks_api_key() -> None:
    secret = "sk-live-secret-9876543210"
    client = LLMClient(_make_config(api_key=secret))

    assert secret not in repr(client)
    assert secret not in str(client)
    assert "sk-***3210" in repr(client)
