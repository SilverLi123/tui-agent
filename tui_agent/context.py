"""Model-agnostic token estimation and conversation context compression."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
import math
from typing import Any

from tui_agent.conversation import Conversation
from tui_agent.llm import LLMClient, LLMError

DEFAULT_MAX_CONTEXT_TOKENS = 6000
DEFAULT_KEEP_RECENT_TURNS = 3
MESSAGE_OVERHEAD_TOKENS = 4
FALLBACK_MAX_CHARS = 1200

COMPRESSION_SYSTEM_PROMPT = (
    "You summarize earlier conversation history for an AI coding assistant. "
    "Produce a concise bullet list preserving key user goals, technical decisions, "
    "file paths, errors, and constraints. Omit pleasantries and repetition."
)


@dataclass(frozen=True)
class CompressionResult:
    """Outcome of a context compression check or operation."""

    compressed: bool
    compressed_turns: int
    tokens_before: int
    tokens_after: int
    used_fallback: bool = False
    summary: str | None = None


def _is_cjk_char(ch: str) -> bool:
    code = ord(ch)
    return (
        0x4E00 <= code <= 0x9FFF
        or 0x3400 <= code <= 0x4DBF
        or 0x3000 <= code <= 0x303F
        or 0xFF00 <= code <= 0xFFEF
    )


def estimate_text_tokens(text: str) -> int:
    """Estimate token count for mixed Latin/CJK text without model-specific tokenizers.

    Heuristic: ~1 token per CJK character and ~1 token per 4 non-CJK characters.
    """
    if not text:
        return 0

    cjk_count = sum(1 for ch in text if _is_cjk_char(ch))
    other_count = len(text) - cjk_count
    return cjk_count + math.ceil(other_count / 4)


def estimate_messages_tokens(messages: Sequence[Mapping[str, Any]]) -> int:
    """Estimate total tokens across a sequence of OpenAI-compatible chat messages."""
    total = 0
    for message in messages:
        total += MESSAGE_OVERHEAD_TOKENS
        role = message.get("role")
        if isinstance(role, str):
            total += estimate_text_tokens(role)

        content = message.get("content")
        if isinstance(content, str):
            total += estimate_text_tokens(content)

        tool_calls = message.get("tool_calls")
        if tool_calls:
            total += estimate_text_tokens(
                json.dumps(tool_calls, ensure_ascii=False, default=str)
            )
    return total


def _format_transcript(
    existing_summary: str | None,
    older_messages: Sequence[Mapping[str, str]],
) -> str:
    sections: list[str] = []
    if existing_summary:
        sections.append(f"Existing summary:\n{existing_summary}")

    dialogue_lines = [
        f"{msg['role'].upper()}: {msg['content']}" for msg in older_messages
    ]
    sections.append("Earlier dialogue turns to fold into the summary:\n" + "\n".join(dialogue_lines))
    return "\n\n".join(sections)


def _fallback_summarize(
    existing_summary: str | None,
    older_messages: Sequence[Mapping[str, str]],
    *,
    max_chars: int = FALLBACK_MAX_CHARS,
) -> str:
    """Deterministic local fallback summary used if LLM summarization fails."""
    lines: list[str] = []
    if existing_summary:
        lines.append(existing_summary.strip())

    for msg in older_messages:
        role = msg["role"].capitalize()
        snippet = " ".join(msg["content"].splitlines()).strip()
        if len(snippet) > 160:
            snippet = f"{snippet[:157]}..."
        lines.append(f"- {role}: {snippet}")

    combined = "\n".join(lines)
    if len(combined) > max_chars:
        return f"{combined[: max_chars - 3]}..."
    return combined


class ContextCompressor:
    """Monitor estimated conversation token usage and summarize older turns when needed."""

    def __init__(
        self,
        *,
        max_tokens: int = DEFAULT_MAX_CONTEXT_TOKENS,
        keep_recent_turns: int = DEFAULT_KEEP_RECENT_TURNS,
    ) -> None:
        if (
            isinstance(max_tokens, bool)
            or not isinstance(max_tokens, int)
            or max_tokens <= 0
        ):
            raise ValueError("max_tokens must be a positive integer.")
        if (
            isinstance(keep_recent_turns, bool)
            or not isinstance(keep_recent_turns, int)
            or keep_recent_turns < 0
        ):
            raise ValueError("keep_recent_turns must be a non-negative integer.")

        self.max_tokens = max_tokens
        self.keep_recent_turns = keep_recent_turns

    def estimate_tokens(
        self,
        conversation: Conversation,
        pending_user_input: str | None = None,
    ) -> int:
        """Estimate token count for the conversation (optionally including pending input)."""
        return estimate_messages_tokens(
            conversation.to_messages(pending_user_input=pending_user_input)
        )

    def should_compress(
        self,
        conversation: Conversation,
        pending_user_input: str | None = None,
    ) -> bool:
        """Return True when estimated tokens exceed max_tokens and old turns exist."""
        if conversation.turn_count <= self.keep_recent_turns:
            return False
        return self.estimate_tokens(conversation, pending_user_input) > self.max_tokens

    def compress(
        self,
        conversation: Conversation,
        client: LLMClient,
    ) -> CompressionResult:
        """Fold older conversation turns into a concise summary using the LLM (with fallback)."""
        tokens_before = self.estimate_tokens(conversation)
        if conversation.turn_count <= self.keep_recent_turns:
            return CompressionResult(
                compressed=False,
                compressed_turns=0,
                tokens_before=tokens_before,
                tokens_after=tokens_before,
                summary=conversation.summary,
            )

        raw_history = conversation.history_messages()
        cutoff = len(raw_history) - self.keep_recent_turns * 2
        older_messages = raw_history[:cutoff]

        transcript = _format_transcript(conversation.summary, older_messages)
        summary_messages = [
            {"role": "system", "content": COMPRESSION_SYSTEM_PROMPT},
            {"role": "user", "content": transcript},
        ]

        used_fallback = False
        try:
            summary_text = client.chat(summary_messages).strip()
            if not summary_text:
                raise LLMError("Model returned an empty summary.")
        except LLMError:
            # 摘要请求失败时回退到本地确定性截断摘要，确保主对话流程不中断
            summary_text = _fallback_summarize(conversation.summary, older_messages)
            used_fallback = True

        compressed_turns = conversation.apply_compression(
            summary_text,
            self.keep_recent_turns,
        )
        tokens_after = self.estimate_tokens(conversation)
        return CompressionResult(
            compressed=compressed_turns > 0,
            compressed_turns=compressed_turns,
            tokens_before=tokens_before,
            tokens_after=tokens_after,
            used_fallback=used_fallback,
            summary=conversation.summary,
        )

    def maybe_compress(
        self,
        conversation: Conversation,
        client: LLMClient,
        pending_user_input: str | None = None,
    ) -> CompressionResult:
        """Compress the conversation only when estimated tokens exceed max_tokens."""
        if not self.should_compress(conversation, pending_user_input):
            current_tokens = self.estimate_tokens(conversation)
            return CompressionResult(
                compressed=False,
                compressed_turns=0,
                tokens_before=current_tokens,
                tokens_after=current_tokens,
                summary=conversation.summary,
            )
        return self.compress(conversation, client)
