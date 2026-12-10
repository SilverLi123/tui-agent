"""Unit tests for the multi-turn Conversation state manager."""

import pytest

from tui_agent.conversation import Conversation, DEFAULT_SYSTEM_PROMPT


def test_default_system_prompt_is_included() -> None:
    conversation = Conversation()

    assert conversation.system_prompt == DEFAULT_SYSTEM_PROMPT
    assert conversation.turn_count == 0
    assert conversation.messages == [
        {"role": "system", "content": DEFAULT_SYSTEM_PROMPT}
    ]


@pytest.mark.parametrize("disabled_prompt", [None, "", "   \t\n "])
def test_disabled_system_prompt_omits_system_message(
    disabled_prompt: str | None,
) -> None:
    conversation = Conversation(system_prompt=disabled_prompt)

    assert conversation.system_prompt is None
    assert conversation.messages == []
    assert conversation.to_messages("Hello") == [{"role": "user", "content": "Hello"}]


def test_multi_turn_history_and_pending_user_input() -> None:
    conversation = Conversation(system_prompt="  You are concise.  ")

    first_payload = conversation.to_messages(pending_user_input="Hi")
    assert first_payload == [
        {"role": "system", "content": "You are concise."},
        {"role": "user", "content": "Hi"},
    ]
    # 仅构造待发送消息时，不应修改内部历史
    assert conversation.turn_count == 0

    conversation.add_turn("Hi", "Hello!")
    assert conversation.turn_count == 1

    second_payload = conversation.to_messages(pending_user_input="How are you?")
    assert second_payload == [
        {"role": "system", "content": "You are concise."},
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello!"},
        {"role": "user", "content": "How are you?"},
    ]


def test_clear_removes_turns_and_preserves_system_prompt() -> None:
    conversation = Conversation(system_prompt="Stay helpful.")
    conversation.add_turn("Q1", "A1")
    conversation.add_turn("Q2", "A2")

    cleared = conversation.clear()

    assert cleared == 2
    assert conversation.turn_count == 0
    assert conversation.system_prompt == "Stay helpful."
    assert conversation.messages == [{"role": "system", "content": "Stay helpful."}]


def test_returned_messages_are_defensive_copies() -> None:
    conversation = Conversation(system_prompt="Original system")
    conversation.add_turn("Hello", "World")

    snapshot = conversation.messages
    snapshot[0]["content"] = "Tampered"
    snapshot.append({"role": "user", "content": "Injected"})

    assert conversation.messages == [
        {"role": "system", "content": "Original system"},
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "World"},
    ]


def test_invalid_inputs_raise_value_error() -> None:
    with pytest.raises(ValueError):
        Conversation(system_prompt=123)  # type: ignore[arg-type]

    conversation = Conversation()
    with pytest.raises(ValueError):
        conversation.to_messages(pending_user_input="   ")
    with pytest.raises(ValueError):
        conversation.add_turn("   ", "reply")
    with pytest.raises(ValueError):
        conversation.add_turn("hello", None)  # type: ignore[arg-type]
