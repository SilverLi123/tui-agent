"""Multi-turn conversation state and message history management."""

DEFAULT_SYSTEM_PROMPT = "You are a helpful, concise terminal AI assistant."


class Conversation:
    """Manage system prompt and multi-turn OpenAI-compatible chat messages."""

    def __init__(self, system_prompt: str | None = DEFAULT_SYSTEM_PROMPT) -> None:
        if system_prompt is not None:
            if not isinstance(system_prompt, str):
                raise ValueError("system_prompt must be a string or None.")
            cleaned_prompt = system_prompt.strip()
            self._system_prompt: str | None = cleaned_prompt or None
        else:
            self._system_prompt = None

        # 仅保存已完成轮次的 user / assistant 成对消息，避免失败请求污染上下文
        self._history: list[dict[str, str]] = []
        # 早期历史被压缩后保存在此处，按需并入首条 system 消息
        self._summary: str | None = None

    @property
    def system_prompt(self) -> str | None:
        """Return the active system prompt, or None when disabled."""
        return self._system_prompt

    @property
    def summary(self) -> str | None:
        """Return the compressed summary of earlier turns, if any."""
        return self._summary

    @property
    def turn_count(self) -> int:
        """Return the number of uncompacted user/assistant turns in history."""
        return len(self._history) // 2

    @property
    def messages(self) -> list[dict[str, str]]:
        """Return a copy of all persisted messages including the system prompt."""
        return self.to_messages()

    def _build_system_content(self) -> str | None:
        """Combine system_prompt and earlier summary into a single system message."""
        if self._system_prompt is not None and self._summary is not None:
            return (
                f"{self._system_prompt}\n\n"
                f"[Earlier Conversation Summary]\n{self._summary}"
            )
        if self._system_prompt is not None:
            return self._system_prompt
        if self._summary is not None:
            return f"[Earlier Conversation Summary]\n{self._summary}"
        return None

    def to_messages(
        self,
        pending_user_input: str | None = None,
    ) -> list[dict[str, str]]:
        """Build an OpenAI-compatible messages list ready for LLMClient.chat().

        Returns fresh dict copies so callers cannot mutate internal history.
        """
        messages: list[dict[str, str]] = []
        system_content = self._build_system_content()
        if system_content is not None:
            messages.append({"role": "system", "content": system_content})

        messages.extend(dict(message) for message in self._history)

        if pending_user_input is not None:
            if not isinstance(pending_user_input, str) or not pending_user_input.strip():
                raise ValueError("pending_user_input must be a non-empty string.")
            messages.append({"role": "user", "content": pending_user_input})

        return messages

    def history_messages(self) -> list[dict[str, str]]:
        """Return a copy of raw uncompacted user/assistant history messages."""
        return [dict(message) for message in self._history]

    def apply_compression(self, summary: str, keep_recent_turns: int) -> int:
        """Replace older turns with a summary while preserving the most recent turns.

        Returns the number of older turns folded into the summary.
        """
        if not isinstance(summary, str) or not summary.strip():
            raise ValueError("summary must be a non-empty string.")
        if (
            isinstance(keep_recent_turns, bool)
            or not isinstance(keep_recent_turns, int)
            or keep_recent_turns < 0
        ):
            raise ValueError("keep_recent_turns must be a non-negative integer.")

        total_turns = self.turn_count
        if total_turns <= keep_recent_turns:
            return 0

        compressed_turns = total_turns - keep_recent_turns
        keep_message_count = keep_recent_turns * 2
        self._history = (
            self._history[-keep_message_count:] if keep_message_count > 0 else []
        )
        self._summary = summary.strip()
        return compressed_turns

    def add_turn(self, user_content: str, assistant_content: str) -> None:
        """Record one completed user/assistant exchange into conversation history."""
        if not isinstance(user_content, str) or not user_content.strip():
            raise ValueError("user_content must be a non-empty string.")
        if not isinstance(assistant_content, str):
            raise ValueError("assistant_content must be a string.")

        self._history.append({"role": "user", "content": user_content})
        self._history.append({"role": "assistant", "content": assistant_content})

    def clear(self) -> int:
        """Clear all conversation turns and summary while keeping system_prompt intact.

        Returns the number of cleared turns.
        """
        cleared_turns = self.turn_count
        self._history.clear()
        self._summary = None
        return cleared_turns
