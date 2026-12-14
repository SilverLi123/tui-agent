"""Offline unit tests for the Rich TUI and multi-turn chat flow."""

from io import StringIO
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from rich.console import Console

from tui_agent.command_tools import register_command_tools
from tui_agent.config import APIConfig, ConfigError
from tui_agent.context import ContextCompressor
from tui_agent.conversation import Conversation
from tui_agent.llm import LLMClient
from tui_agent.permissions import PermissionLevel, PermissionManager
from tui_agent.readonly_tools import register_readonly_tools
from tui_agent.tools import ToolRegistry
from tui_agent.tui import ChatTUI, main
from tui_agent.workspace import Workspace
from tui_agent.write_tools import register_write_tools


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


def test_tui_renders_tool_calls_and_results_with_readonly_workspace(
    tmp_path: Path,
) -> None:
    (tmp_path / "notes.txt").write_text("hello workspace\n", encoding="utf-8")
    workspace = Workspace(tmp_path)
    registry = ToolRegistry()
    register_readonly_tools(registry, workspace)

    call_index = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal call_index
        call_index += 1
        if call_index == 1:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "call_read_1",
                                        "type": "function",
                                        "function": {
                                            "name": "read_file",
                                            "arguments": '{"path": "notes.txt"}',
                                        },
                                    }
                                ],
                            },
                            "finish_reason": "tool_calls",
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
                            "content": "The file says hello workspace.",
                        },
                        "finish_reason": "stop",
                    }
                ]
            },
        )

    console, buffer = _make_console()
    conversation = Conversation(system_prompt="Be concise.")
    tui = ChatTUI(
        _make_mock_client(handler),
        conversation,
        registry=registry,
        workspace=workspace,
        console=console,
        input_func=_make_input_sequence(["Read notes.txt", "/exit"]),
    )

    exit_code = tui.run()
    output = buffer.getvalue()

    assert exit_code == 0
    assert "Workspace:" in output
    assert "list_files, read_file" in output
    assert "Tool Call" in output
    assert "read_file" in output
    assert "Tool Result (OK)" in output
    assert "The file says hello workspace." in output
    assert conversation.turn_count == 1


def test_tui_renders_tool_error_and_catches_max_tool_rounds(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("API_KEY=secret\n", encoding="utf-8")
    workspace = Workspace(tmp_path)
    registry = ToolRegistry()
    register_readonly_tools(registry, workspace)

    def handler(_request: httpx.Request) -> httpx.Response:
        # 持续尝试读取受保护的 .env，验证工具错误面板展示以及超过轮次限制后不崩溃
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_env",
                                    "type": "function",
                                    "function": {
                                        "name": "read_file",
                                        "arguments": '{"path": ".env"}',
                                    },
                                }
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ]
            },
        )

    console, buffer = _make_console()
    conversation = Conversation(system_prompt=None)
    tui = ChatTUI(
        _make_mock_client(handler),
        conversation,
        registry=registry,
        workspace=workspace,
        max_tool_rounds=1,
        console=console,
        input_func=_make_input_sequence(["Show .env", "/exit"]),
    )

    exit_code = tui.run()
    output = buffer.getvalue()

    assert exit_code == 0
    assert "Tool Result (Error)" in output
    assert "protected" in output
    assert "Error" in output
    assert "maximum tool-calling rounds" in output
    assert conversation.turn_count == 0


def test_tools_command_displays_registered_tools_and_empty_notice(
    tmp_path: Path,
) -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        raise AssertionError("LLM should not be called")

    # 空工具表
    console_empty, buffer_empty = _make_console()
    tui_empty = ChatTUI(
        _make_mock_client(handler),
        console=console_empty,
        input_func=_make_input_sequence(["/tools", "/exit"]),
    )
    assert tui_empty.run() == 0
    assert "No tools registered." in buffer_empty.getvalue()

    # 注册只读工具后
    workspace = Workspace(tmp_path)
    registry = ToolRegistry()
    register_readonly_tools(registry, workspace)
    console_full, buffer_full = _make_console()
    tui_full = ChatTUI(
        _make_mock_client(handler),
        registry=registry,
        workspace=workspace,
        console=console_full,
        input_func=_make_input_sequence(["/tools", "/exit"]),
    )
    assert tui_full.run() == 0
    output_full = buffer_full.getvalue()
    assert "Registered Tools" in output_full
    assert "list_files" in output_full
    assert "read_file" in output_full


def test_main_handles_workspace_and_max_tool_rounds_args(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("tui_agent.tui.load_config", lambda: _make_config())

    # 无效工作区路径
    missing_dir = tmp_path / "missing-workspace"
    console_err, buffer_err = _make_console()
    assert main(["--workspace", str(missing_dir)], console=console_err) == 1
    assert "Workspace Error" in buffer_err.getvalue()

    # 非法 max-tool-rounds
    console_bad_rounds, buffer_bad_rounds = _make_console()
    assert (
        main(
            ["--workspace", str(tmp_path), "--max-tool-rounds", "0"],
            console=console_bad_rounds,
        )
        == 1
    )
    assert "max_tool_rounds" in buffer_bad_rounds.getvalue()

    # 正常启动参数装配校验
    captured: dict[str, Any] = {}

    def fake_run(self: ChatTUI) -> int:
        captured["workspace"] = self.workspace.root if self.workspace else None
        captured["tools"] = self.registry.list_names()
        captured["max_tool_rounds"] = self.agent.max_tool_rounds
        return 0

    monkeypatch.setattr(ChatTUI, "run", fake_run)
    console_ok, _ = _make_console()
    exit_code = main(
        ["--workspace", str(tmp_path), "--max-tool-rounds", "3"],
        console=console_ok,
    )

    assert exit_code == 0
    assert captured["workspace"] == tmp_path.resolve()
    assert captured["tools"] == [
        "list_files",
        "read_file",
        "write_file",
        "edit_file",
        "run_command",
    ]
    assert captured["max_tool_rounds"] == 3


def test_tui_interactive_approval_for_sensitive_tool() -> None:
    executed_targets: list[str] = []
    permission_manager = PermissionManager()
    registry = ToolRegistry(permission_manager=permission_manager)
    registry.register(
        "touch_memory",
        "Mutate an in-memory record.",
        {
            "type": "object",
            "properties": {"target": {"type": "string"}},
            "required": ["target"],
            "additionalProperties": False,
        },
        func=lambda target: (executed_targets.append(target), f"updated:{target}")[1],
        permission=PermissionLevel.SENSITIVE,
    )

    call_index = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal call_index
        call_index += 1
        # 第 1 轮：尝试调用敏感工具（用户拒绝）-> 模型回应已取消
        # 第 2 轮：再次调用敏感工具（用户输入 y 批准）-> 执行成功 -> 模型回应完成
        if call_index in (1, 3):
            target = "first.txt" if call_index == 1 else "second.txt"
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": f"call_{call_index}",
                                        "type": "function",
                                        "function": {
                                            "name": "touch_memory",
                                            "arguments": json.dumps({"target": target}),
                                        },
                                    }
                                ],
                            },
                            "finish_reason": "tool_calls",
                        }
                    ]
                },
            )
        reply = "Cancelled first." if call_index == 2 else "Updated second."
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": reply}}]},
        )

    console, buffer = _make_console()
    tui = ChatTUI(
        _make_mock_client(handler),
        Conversation(system_prompt=None),
        registry=registry,
        console=console,
        # 交互序列：/tools -> 第 1 轮提问 -> 审批输入 n -> 第 2 轮提问 -> 审批输入 y -> /exit
        input_func=_make_input_sequence(
            ["/tools", "Update first", "n", "Update second", "y", "/exit"]
        ),
    )
    permission_manager.approval_handler = tui.prompt_for_approval

    exit_code = tui.run()
    output = buffer.getvalue()

    assert exit_code == 0
    assert "sensitive" in output
    assert "Approval Required" in output
    assert "Tool Result (Error)" in output
    assert "Cancelled first." in output
    assert "Tool Result (OK)" in output
    assert "Updated second." in output
    assert executed_targets == ["second.txt"]


def test_tui_edit_file_shows_diff_preview_and_writes_only_after_approval(
    tmp_path: Path,
) -> None:
    target = tmp_path / "greeting.txt"
    target.write_text("Hello world\n", encoding="utf-8")

    workspace = Workspace(tmp_path)
    permission_manager = PermissionManager()
    registry = ToolRegistry(permission_manager=permission_manager)
    register_readonly_tools(registry, workspace)
    register_write_tools(registry, workspace)

    call_index = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal call_index
        call_index += 1
        if call_index == 1:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "call_edit_1",
                                        "type": "function",
                                        "function": {
                                            "name": "edit_file",
                                            "arguments": json.dumps(
                                                {
                                                    "path": "greeting.txt",
                                                    "old_text": "Hello world",
                                                    "new_text": "Hello TUI Agent",
                                                }
                                            ),
                                        },
                                    }
                                ],
                            },
                            "finish_reason": "tool_calls",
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
                            "content": "Updated greeting.txt as requested.",
                        }
                    }
                ]
            },
        )

    console, buffer = _make_console()
    tui = ChatTUI(
        _make_mock_client(handler),
        Conversation(system_prompt=None),
        registry=registry,
        workspace=workspace,
        console=console,
        input_func=_make_input_sequence(["Change greeting", "y", "/exit"]),
    )
    permission_manager.approval_handler = tui.prompt_for_approval

    exit_code = tui.run()
    output = buffer.getvalue()

    assert exit_code == 0
    assert "Approval Required" in output
    assert "Diff Preview:" in output
    assert "-Hello world" in output
    assert "+Hello TUI Agent" in output
    assert "Updated greeting.txt as requested." in output
    assert target.read_text(encoding="utf-8") == "Hello TUI Agent\n"


def test_tui_run_command_shows_preview_and_executes_after_approval(
    tmp_path: Path,
) -> None:
    workspace = Workspace(tmp_path)
    permission_manager = PermissionManager()
    registry = ToolRegistry(permission_manager=permission_manager)
    register_command_tools(registry, workspace)

    call_index = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal call_index
        call_index += 1
        if call_index == 1:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "call_cmd_1",
                                        "type": "function",
                                        "function": {
                                            "name": "run_command",
                                            "arguments": json.dumps({"command": "echo hello-cmd"}),
                                        },
                                    }
                                ],
                            },
                            "finish_reason": "tool_calls",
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
                            "content": "Command printed hello-cmd.",
                        }
                    }
                ]
            },
        )

    console, buffer = _make_console()
    tui = ChatTUI(
        _make_mock_client(handler),
        Conversation(system_prompt=None),
        registry=registry,
        workspace=workspace,
        console=console,
        input_func=_make_input_sequence(["Run echo", "y", "/exit"]),
    )
    permission_manager.approval_handler = tui.prompt_for_approval

    exit_code = tui.run()
    output = buffer.getvalue()

    assert exit_code == 0
    assert "Approval Required" in output
    assert "Preview:" in output
    assert "Command: echo hello-cmd" in output
    assert "Tool Result (OK)" in output
    assert "Command printed hello-cmd." in output


def test_tui_context_and_compact_commands() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "- Earlier: user tested Q1 and Q2.",
                        }
                    }
                ]
            },
        )

    conv = Conversation(system_prompt="Be concise.")
    conv.add_turn("Q1", "A1")
    conv.add_turn("Q2", "A2")
    conv.add_turn("Q3", "A3")

    console, buffer = _make_console()
    tui = ChatTUI(
        _make_mock_client(handler),
        conv,
        compressor=ContextCompressor(max_tokens=5000, keep_recent_turns=1),
        console=console,
        input_func=_make_input_sequence(["/context", "/compact", "/compact", "/context", "/exit"]),
    )

    exit_code = tui.run()
    output = buffer.getvalue()

    assert exit_code == 0
    assert "Context Status" in output
    assert "Context compressed: folded 2 earlier turn(s)" in output
    assert "Nothing to compact" in output
    assert "Earlier summary: yes" in output
    assert conv.turn_count == 1
