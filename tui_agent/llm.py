"""OpenAI-compatible Chat Completions API client."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
from typing import Any

import httpx

from tui_agent.config import APIConfig, mask_api_key

DEFAULT_TIMEOUT = 30.0
CHAT_COMPLETIONS_PATH = "/chat/completions"


class LLMError(RuntimeError):
    """Base exception raised when an LLM API call fails."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class LLMTimeoutError(LLMError):
    """Raised when the API request exceeds the configured timeout."""


class LLMAuthError(LLMError):
    """Raised when authentication or authorization fails (HTTP 401/403)."""


class LLMModelNotFoundError(LLMError):
    """Raised when the requested model or API endpoint is not found (HTTP 404)."""


class LLMResponseError(LLMError):
    """Raised when the API response payload or tool call format is invalid."""


@dataclass(frozen=True)
class ToolCall:
    """Structured representation of a single model tool call."""

    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class LLMResponse:
    """Structured response from an OpenAI-compatible Chat Completions call."""

    content: str | None = None
    tool_calls: tuple[ToolCall, ...] = ()
    finish_reason: str | None = None

    @property
    def has_tool_calls(self) -> bool:
        """Return True when the model requested one or more tool calls."""
        return bool(self.tool_calls)


def _sanitize_text(text: str, api_key: str) -> str:
    """Mask the API key if it ever appears inside an error message."""
    if api_key and api_key in text:
        return text.replace(api_key, mask_api_key(api_key))
    return text


def _validate_messages(messages: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Validate and normalize chat messages into a plain list of dicts."""
    if isinstance(messages, (str, bytes)) or not messages:
        raise ValueError("messages must be a non-empty sequence of message dicts.")

    normalized: list[dict[str, Any]] = []
    for index, message in enumerate(messages):
        if not isinstance(message, Mapping):
            raise ValueError(f"messages[{index}] must be a dict with 'role' and 'content'.")

        role = message.get("role")
        if not isinstance(role, str) or not role.strip():
            raise ValueError(f"messages[{index}]['role'] must be a non-empty string.")
        stripped_role = role.strip()

        content = message.get("content")
        tool_calls = message.get("tool_calls")
        # 仅当 assistant 携带非空 tool_calls 时，允许协议层 content 为 None
        allow_null_content = (
            stripped_role == "assistant"
            and isinstance(tool_calls, list)
            and len(tool_calls) > 0
        )
        if content is None:
            if not allow_null_content:
                raise ValueError(f"messages[{index}]['content'] must be a string.")
        elif not isinstance(content, str):
            raise ValueError(f"messages[{index}]['content'] must be a string.")

        entry: dict[str, Any] = {"role": stripped_role, "content": content}

        if tool_calls is not None:
            if not isinstance(tool_calls, list):
                raise ValueError(f"messages[{index}]['tool_calls'] must be a list.")
            entry["tool_calls"] = tool_calls

        if "tool_call_id" in message and message["tool_call_id"] is not None:
            tool_call_id = message["tool_call_id"]
            if not isinstance(tool_call_id, str) or not tool_call_id.strip():
                raise ValueError(
                    f"messages[{index}]['tool_call_id'] must be a non-empty string."
                )
            entry["tool_call_id"] = tool_call_id.strip()

        if "name" in message and message["name"] is not None:
            name = message["name"]
            if not isinstance(name, str) or not name.strip():
                raise ValueError(f"messages[{index}]['name'] must be a non-empty string.")
            entry["name"] = name.strip()

        normalized.append(entry)

    return normalized


def _validate_tools(
    tools: Sequence[Mapping[str, Any]] | None,
) -> list[dict[str, Any]] | None:
    """Validate OpenAI-compatible function tool definitions before sending."""
    if tools is None:
        return None
    if isinstance(tools, (str, bytes)) or not isinstance(tools, Sequence):
        raise ValueError("tools must be a sequence of tool definition dicts.")
    # 部分兼容网关不接受空的 tools: []，空序列时直接省略该字段
    if not tools:
        return None

    normalized: list[dict[str, Any]] = []
    for index, tool in enumerate(tools):
        if not isinstance(tool, Mapping):
            raise ValueError(f"tools[{index}] must be a dict.")
        if tool.get("type") != "function":
            raise ValueError(f"tools[{index}]['type'] must be 'function'.")

        function = tool.get("function")
        if not isinstance(function, Mapping):
            raise ValueError(f"tools[{index}]['function'] must be a dict.")

        name = function.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(
                f"tools[{index}]['function']['name'] must be a non-empty string."
            )

        normalized_tool = dict(tool)
        normalized_function = dict(function)
        normalized_function["name"] = name.strip()
        normalized_tool["function"] = normalized_function
        normalized.append(normalized_tool)

    return normalized


def _extract_error_detail(response: httpx.Response, api_key: str) -> str:
    """Extract a readable, sanitized error description from a non-2xx response."""
    detail = ""
    try:
        payload = response.json()
    except ValueError:
        payload = None

    if isinstance(payload, dict):
        error_obj = payload.get("error")
        if isinstance(error_obj, dict) and isinstance(error_obj.get("message"), str):
            detail = error_obj["message"]
        elif isinstance(error_obj, str):
            detail = error_obj
        elif isinstance(payload.get("message"), str):
            detail = payload["message"]
        elif isinstance(payload.get("detail"), str):
            detail = payload["detail"]

    if not detail:
        detail = response.text.strip()[:200]

    return _sanitize_text(detail, api_key)


def _raise_for_error_response(
    response: httpx.Response,
    *,
    model: str,
    api_key: str,
) -> None:
    """Map HTTP error responses to specific LLMError subclasses."""
    status = response.status_code
    detail = _extract_error_detail(response, api_key)
    suffix = f" Details: {detail}" if detail else ""

    if status in (401, 403):
        raise LLMAuthError(
            f"API authentication failed (HTTP {status}). "
            f"Please check your API_KEY and permissions.{suffix}",
            status_code=status,
        )

    if status == 404:
        raise LLMModelNotFoundError(
            f"Model {model!r} or endpoint was not found (HTTP 404). "
            f"Please check MODEL and BASE_URL.{suffix}",
            status_code=status,
        )

    if status == 429:
        raise LLMError(
            f"API rate limit or quota exceeded (HTTP 429).{suffix}",
            status_code=status,
        )

    raise LLMError(
        f"API request failed with HTTP {status}.{suffix}",
        status_code=status,
    )


def _parse_tool_call(raw_call: Any, index: int) -> ToolCall:
    """Parse and validate a single OpenAI-compatible tool call entry."""
    if not isinstance(raw_call, dict):
        raise LLMResponseError(
            f"API response 'tool_calls[{index}]' must be a JSON object."
        )

    call_id = raw_call.get("id")
    if not isinstance(call_id, str) or not call_id.strip():
        raise LLMResponseError(
            f"API response 'tool_calls[{index}].id' must be a non-empty string."
        )

    if raw_call.get("type") != "function":
        raise LLMResponseError(
            f"API response 'tool_calls[{index}].type' must be 'function'."
        )

    function = raw_call.get("function")
    if not isinstance(function, dict):
        raise LLMResponseError(
            f"API response 'tool_calls[{index}].function' must be a JSON object."
        )

    name = function.get("name")
    if not isinstance(name, str) or not name.strip():
        raise LLMResponseError(
            f"API response 'tool_calls[{index}].function.name' must be a non-empty string."
        )
    stripped_name = name.strip()

    raw_arguments = function.get("arguments")
    if not isinstance(raw_arguments, str):
        raise LLMResponseError(
            f"API response 'tool_calls[{index}].function.arguments' must be a JSON string."
        )

    # OpenAI 协议将函数参数编码为 JSON 字符串，需解析并确认顶层为对象（dict）
    try:
        parsed_arguments = json.loads(raw_arguments)
    except json.JSONDecodeError as exc:
        raise LLMResponseError(
            f"Invalid JSON in tool call {stripped_name!r} (index {index}) "
            f"arguments: {exc.msg}."
        ) from exc

    if not isinstance(parsed_arguments, dict):
        raise LLMResponseError(
            f"Tool call {stripped_name!r} (index {index}) arguments must decode "
            "to a JSON object."
        )

    return ToolCall(
        id=call_id.strip(),
        name=stripped_name,
        arguments=parsed_arguments,
    )


def _parse_response(response: httpx.Response) -> LLMResponse:
    """Parse a Chat Completions JSON response into a structured LLMResponse."""
    try:
        data: Any = response.json()
    except ValueError as exc:
        raise LLMResponseError("Failed to parse API response as valid JSON.") from exc

    if not isinstance(data, dict):
        raise LLMResponseError(
            "Unexpected API response format: expected a JSON object."
        )

    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise LLMResponseError("API response is missing a non-empty 'choices' list.")

    first_choice = choices[0]
    if not isinstance(first_choice, dict):
        raise LLMResponseError("API response contains an invalid choice entry.")

    finish_reason = first_choice.get("finish_reason")
    if finish_reason is not None and not isinstance(finish_reason, str):
        raise LLMResponseError(
            "API response field 'choices[0].finish_reason' must be a string or null."
        )

    message = first_choice.get("message")
    if not isinstance(message, dict):
        raise LLMResponseError("API response is missing 'choices[0].message'.")

    content = message.get("content")
    if content is not None and not isinstance(content, str):
        raise LLMResponseError(
            "API response field 'choices[0].message.content' must be a string or null."
        )

    raw_tool_calls = message.get("tool_calls")
    if raw_tool_calls is None:
        parsed_tool_calls: tuple[ToolCall, ...] = ()
    elif isinstance(raw_tool_calls, list):
        parsed_tool_calls = tuple(
            _parse_tool_call(raw_call, index)
            for index, raw_call in enumerate(raw_tool_calls)
        )
    else:
        raise LLMResponseError(
            "API response field 'choices[0].message.tool_calls' must be a list."
        )

    # 文本与工具调用不能同时缺失，否则说明响应体既无回复又无动作
    if content is None and not parsed_tool_calls:
        raise LLMResponseError(
            "API response must contain text in 'choices[0].message.content' "
            "or a non-empty 'tool_calls' list."
        )

    return LLMResponse(
        content=content,
        tool_calls=parsed_tool_calls,
        finish_reason=finish_reason,
    )


class LLMClient:
    """Minimal client for OpenAI-compatible Chat Completions API."""

    def __init__(
        self,
        config: APIConfig,
        *,
        timeout: float = DEFAULT_TIMEOUT,
        http_client: httpx.Client | None = None,
    ) -> None:
        if timeout <= 0:
            raise ValueError("timeout must be greater than 0.")
        self.config = config
        self.timeout = timeout
        # 允许在测试中注入带 MockTransport 的 httpx.Client，避免发送真实网络请求
        self._http_client = http_client

    def __repr__(self) -> str:
        # 复用 APIConfig.__repr__，确保打印客户端对象时不会泄露完整 API_KEY
        return f"LLMClient(config={self.config!r}, timeout={self.timeout!r})"

    @property
    def endpoint(self) -> str:
        """Full Chat Completions URL derived from BASE_URL."""
        return f"{self.config.base_url.rstrip('/')}{CHAT_COMPLETIONS_PATH}"

    def _post(self, payload: dict[str, Any]) -> httpx.Response:
        headers = {
            "Authorization": f"Bearer {self.config.api_key}",
            "Content-Type": "application/json",
        }
        if self._http_client is not None:
            return self._http_client.post(
                self.endpoint,
                headers=headers,
                json=payload,
                timeout=self.timeout,
            )

        # 未注入外部客户端时使用上下文管理器，确保每次请求结束后及时释放连接
        with httpx.Client(timeout=self.timeout) as client:
            return client.post(self.endpoint, headers=headers, json=payload)

    def complete(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
    ) -> LLMResponse:
        """Send chat messages (and optional tools) and return a structured LLMResponse."""
        normalized_messages = _validate_messages(messages)
        normalized_tools = _validate_tools(tools)

        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": normalized_messages,
        }
        if normalized_tools is not None:
            payload["tools"] = normalized_tools

        try:
            response = self._post(payload)
        except httpx.TimeoutException as exc:
            raise LLMTimeoutError(
                f"API request timed out after {self.timeout}s."
            ) from exc
        except httpx.RequestError as exc:
            safe_error = _sanitize_text(str(exc), self.config.api_key)
            raise LLMError(f"Network error while calling API: {safe_error}") from exc

        if not response.is_success:
            _raise_for_error_response(
                response,
                model=self.config.model,
                api_key=self.config.api_key,
            )

        return _parse_response(response)

    def chat(self, messages: Sequence[Mapping[str, Any]]) -> str:
        """Send chat messages to the model and return its plain text reply."""
        response = self.complete(messages)
        if response.content is None:
            raise LLMResponseError(
                "API response is missing text in 'choices[0].message.content'."
            )
        return response.content
