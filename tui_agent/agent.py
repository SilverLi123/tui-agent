"""Multi-round tool-calling Agent Loop coordinating LLMClient, ToolRegistry, and Conversation."""

from collections.abc import Callable
import json
from typing import Any

from tui_agent.context import CompressionResult, ContextCompressor
from tui_agent.conversation import Conversation
from tui_agent.llm import LLMClient, LLMResponse, ToolCall
from tui_agent.tools import ToolRegistry, ToolResult

DEFAULT_MAX_TOOL_ROUNDS = 5


class AgentError(RuntimeError):
    """Base exception raised during Agent execution."""


class AgentMaxIterationsError(AgentError):
    """Raised when tool-calling rounds exceed max_tool_rounds without a final reply."""


def _tool_call_to_openai_dict(tool_call: ToolCall) -> dict[str, Any]:
    """Serialize a parsed ToolCall back into OpenAI Chat Completions wire format."""
    return {
        "id": tool_call.id,
        "type": "function",
        "function": {
            "name": tool_call.name,
            # OpenAI 协议要求 assistant.tool_calls[*].function.arguments 为 JSON 字符串
            "arguments": json.dumps(tool_call.arguments, ensure_ascii=False),
        },
    }


def _build_assistant_tool_call_message(response: LLMResponse) -> dict[str, Any]:
    """Build an OpenAI-compatible assistant message preserving all tool_calls."""
    return {
        "role": "assistant",
        "content": response.content,
        "tool_calls": [
            _tool_call_to_openai_dict(tool_call)
            for tool_call in response.tool_calls
        ],
    }


class Agent:
    """Coordinate LLMClient, ToolRegistry, and Conversation in a tool-calling loop."""

    def __init__(
        self,
        client: LLMClient,
        registry: ToolRegistry,
        conversation: Conversation,
        max_tool_rounds: int = DEFAULT_MAX_TOOL_ROUNDS,
        *,
        compressor: ContextCompressor | None = None,
        on_tool_call: Callable[[ToolCall], None] | None = None,
        on_tool_result: Callable[[ToolResult], None] | None = None,
        on_context_compressed: Callable[[CompressionResult], None] | None = None,
    ) -> None:
        if (
            isinstance(max_tool_rounds, bool)
            or not isinstance(max_tool_rounds, int)
            or max_tool_rounds <= 0
        ):
            raise ValueError("max_tool_rounds must be a positive integer.")

        self.client = client
        self.registry = registry
        self.conversation = conversation
        self.max_tool_rounds = max_tool_rounds
        self.compressor = compressor
        # 可选的只读观测回调，用于在终端层透明展示工具调用与压缩状态，不耦合具体 UI
        self._on_tool_call = on_tool_call
        self._on_tool_result = on_tool_result
        self._on_context_compressed = on_context_compressed

    def run(self, user_input: str) -> str:
        """Run one user turn through the multi-round tool-calling loop and return final text."""
        if not isinstance(user_input, str) or not user_input.strip():
            raise ValueError("user_input must be a non-empty string.")

        if self.compressor is not None:
            compression = self.compressor.maybe_compress(
                self.conversation,
                self.client,
                pending_user_input=user_input,
            )
            if compression.compressed and self._on_context_compressed is not None:
                self._on_context_compressed(compression)

        # 从 Conversation 复制当前上下文；中间工具调用消息仅追加到此临时列表，不持久化到 Conversation
        messages: list[dict[str, Any]] = list(
            self.conversation.to_messages(pending_user_input=user_input)
        )
        tool_definitions = self.registry.get_definitions()
        tool_rounds = 0

        while True:
            response = self.client.complete(messages, tools=tool_definitions)

            if not response.has_tool_calls:
                if response.content is None:
                    raise AgentError(
                        "LLM returned neither tool_calls nor text content."
                    )
                # 仅在拿到最终文本回复后提交本轮对话，确保任何失败都不会污染 Conversation
                self.conversation.add_turn(user_input, response.content)
                return response.content

            if tool_rounds >= self.max_tool_rounds:
                raise AgentMaxIterationsError(
                    f"Agent exceeded maximum tool-calling rounds ({self.max_tool_rounds})."
                )

            messages.append(_build_assistant_tool_call_message(response))

            # 完整执行本轮全部 tool_calls 并将所有结果（含错误）回填后，再统一请求下一轮模型推理
            for tool_call in response.tool_calls:
                if self._on_tool_call is not None:
                    self._on_tool_call(tool_call)
                result = self.registry.execute(tool_call)
                if self._on_tool_result is not None:
                    self._on_tool_result(result)
                messages.append(result.to_message())

            tool_rounds += 1
