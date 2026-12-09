"""OpenAI-compatible Chat Completions API client."""

from collections.abc import Mapping, Sequence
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


def _sanitize_text(text: str, api_key: str) -> str:
    """Mask the API key if it ever appears inside an error message."""
    if api_key and api_key in text:
        return text.replace(api_key, mask_api_key(api_key))
    return text


def _validate_messages(messages: Sequence[Mapping[str, str]]) -> list[dict[str, str]]:
    """Validate and normalize chat messages into a plain list of dicts."""
    if isinstance(messages, (str, bytes)) or not messages:
        raise ValueError("messages must be a non-empty sequence of message dicts.")

    normalized: list[dict[str, str]] = []
    for index, message in enumerate(messages):
        if not isinstance(message, Mapping):
            raise ValueError(f"messages[{index}] must be a dict with 'role' and 'content'.")

        role = message.get("role")
        content = message.get("content")
        if not isinstance(role, str) or not role.strip():
            raise ValueError(f"messages[{index}]['role'] must be a non-empty string.")
        if not isinstance(content, str):
            raise ValueError(f"messages[{index}]['content'] must be a string.")

        normalized.append({"role": role.strip(), "content": content})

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


def _extract_reply_text(response: httpx.Response) -> str:
    """Parse a Chat Completions JSON response and return the assistant text."""
    try:
        data: Any = response.json()
    except ValueError as exc:
        raise LLMError("Failed to parse API response as valid JSON.") from exc

    if not isinstance(data, dict):
        raise LLMError("Unexpected API response format: expected a JSON object.")

    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise LLMError("API response is missing a non-empty 'choices' list.")

    first_choice = choices[0]
    if not isinstance(first_choice, dict):
        raise LLMError("API response contains an invalid choice entry.")

    message = first_choice.get("message")
    if not isinstance(message, dict):
        raise LLMError("API response is missing 'choices[0].message'.")

    content = message.get("content")
    if not isinstance(content, str):
        raise LLMError("API response is missing text in 'choices[0].message.content'.")

    return content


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

    def chat(self, messages: Sequence[Mapping[str, str]]) -> str:
        """Send chat messages to the model and return its text reply."""
        normalized_messages = _validate_messages(messages)
        payload = {
            "model": self.config.model,
            "messages": normalized_messages,
        }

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

        return _extract_reply_text(response)
