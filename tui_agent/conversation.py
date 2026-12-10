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

    @property
    def system_prompt(self) -> str | None:
        """Return the active system prompt, or None when disabled."""
        return self._system_prompt

    @property
    def turn_count(self) -> int:
        """Return the number of completed user/assistant turns."""
        return len(self._history) // 2

    @property
    def messages(self) -> list[dict[str, str]]:
        """Return a copy of all persisted messages including the system prompt."""
        return self.to_messages()

    def to_messages(
        self,
        pending_user_input: str | None = None,
    ) -> list[dict[str, str]]:
        """Build an OpenAI-compatible messages list ready for LLMClient.chat().

        Returns fresh dict copies so callers cannot mutate internal history.
        """
        messages: list[dict[str, str]] = []
        if self._system_prompt is not None:
            messages.append({"role": "system", "content": self._system_prompt})

        messages.extend(dict(message) for message in self._history)

        if pending_user_input is not None:
            if not isinstance(pending_user_input, str) or not pending_user_input.strip():
                raise ValueError("pending_user_input must be a non-empty string.")
            messages.append({"role": "user", "content": pending_user_input})

        return messages

    def add_turn(self, user_content: str, assistant_content: str) -> None:
        """Record one completed user/assistant exchange into conversation history."""
        if not isinstance(user_content, str) or not user_content.strip():
            raise ValueError("user_content must be a non-empty string.")
        if not isinstance(assistant_content, str):
            raise ValueError("assistant_content must be a string.")

        self._history.append({"role": "user", "content": user_content})
        self._history.append({"role": "assistant", "content": assistant_content})

    def clear(self) -> int:
        """Clear all conversation turns while keeping the system prompt intact.

        Returns the number of cleared turns.
        """
        cleared_turns = self.turn_count
        self._history.clear()
        return cleared_turns
