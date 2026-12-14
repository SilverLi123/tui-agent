"""Rich-based Terminal UI for multi-turn chat sessions."""

import argparse
from collections.abc import Callable, Sequence
import json

from rich.console import Console, Group
from rich.markdown import Markdown
from rich.panel import Panel
from rich.status import Status
from rich.table import Table
from rich.text import Text

from tui_agent.agent import Agent, AgentError, DEFAULT_MAX_TOOL_ROUNDS
from tui_agent.command_tools import register_command_tools
from tui_agent.config import ConfigError, load_config
from tui_agent.context import (
    CompressionResult,
    ContextCompressor,
    DEFAULT_MAX_CONTEXT_TOKENS,
    estimate_messages_tokens,
)
from tui_agent.conversation import Conversation, DEFAULT_SYSTEM_PROMPT
from tui_agent.llm import LLMClient, LLMError, ToolCall
from tui_agent.permissions import ApprovalRequest, PermissionManager
from tui_agent.readonly_tools import register_readonly_tools
from tui_agent.tools import ToolRegistry, ToolResult
from tui_agent.workspace import Workspace, WorkspaceError
from tui_agent.write_tools import register_write_tools

COMMANDS: dict[str, str] = {
    "/help": "Show available commands.",
    "/tools": "List registered tools available to the agent.",
    "/context": "Show current context token estimate and compression settings.",
    "/compact": "Compress older conversation turns into a summary.",
    "/clear": "Clear conversation history (keeps system prompt).",
    "/exit": "Exit the TUI chat session.",
}
USER_PROMPT = "[bold cyan]You >[/bold cyan] "
APPROVAL_PROMPT = "[bold yellow]Approve this action? [y/N] >[/bold yellow] "
TOOL_RESULT_PREVIEW_CHARS = 200


def _format_tool_preview(
    result: ToolResult,
    max_chars: int = TOOL_RESULT_PREVIEW_CHARS,
) -> str:
    """Build a compact single-line preview of a tool result for terminal display."""
    if result.success:
        raw = json.dumps(result.output, ensure_ascii=False, default=str)
    else:
        raw = result.error or "Unknown tool error."

    compact = " ".join(raw.splitlines()).strip()
    if len(compact) > max_chars:
        return f"{compact[: max_chars - 3]}..."
    return compact


def _render_diff_text(preview: str) -> Text:
    """Colorize a unified diff preview safely using Rich Text (no markup parsing)."""
    rendered = Text()
    lines = preview.splitlines()
    for index, line in enumerate(lines):
        if index > 0:
            rendered.append("\n")

        if line.startswith(("+++", "---")):
            style = "bold"
        elif line.startswith("@@"):
            style = "cyan"
        elif line.startswith("+"):
            style = "green"
        elif line.startswith("-"):
            style = "red"
        else:
            style = ""
        rendered.append(line, style=style)
    return rendered


class ChatTUI:
    """Interactive terminal chat interface powered by Rich."""

    def __init__(
        self,
        client: LLMClient,
        conversation: Conversation | None = None,
        *,
        registry: ToolRegistry | None = None,
        workspace: Workspace | None = None,
        max_tool_rounds: int = DEFAULT_MAX_TOOL_ROUNDS,
        compressor: ContextCompressor | None = None,
        console: Console | None = None,
        input_func: Callable[[str], str] | None = None,
    ) -> None:
        self.client = client
        self.conversation = (
            conversation if conversation is not None else Conversation()
        )
        self.registry = registry if registry is not None else ToolRegistry()
        self.workspace = workspace
        self.compressor = compressor
        self.console = console if console is not None else Console()
        # 允许在测试中注入自定义输入函数，无需依赖真实终端交互
        self._input_func = input_func if input_func is not None else self.console.input
        self._active_status: Status | None = None
        self.agent = Agent(
            self.client,
            self.registry,
            self.conversation,
            max_tool_rounds=max_tool_rounds,
            compressor=self.compressor,
            on_tool_call=self.render_tool_call,
            on_tool_result=self.render_tool_result,
            on_context_compressed=self.render_context_compressed,
        )

    def render_welcome(self) -> None:
        """Display the startup banner with active model info (never shows API key)."""
        system_status = (
            "enabled" if self.conversation.system_prompt is not None else "disabled"
        )
        tool_names = self.registry.list_names()
        tools_summary = ", ".join(tool_names) if tool_names else "none"
        lines = [
            f"Model: {self.client.config.model}",
            f"Base URL: {self.client.config.base_url}",
        ]
        if self.workspace is not None:
            lines.append(f"Workspace: {self.workspace.root}")
        lines.extend(
            [
                f"Tools: {tools_summary}",
                f"System Prompt: {system_status}",
                "Commands: /help, /tools, /context, /compact, /clear, /exit (or Ctrl+D)",
            ]
        )
        panel = Panel(
            Text("\n".join(lines)),
            title="[bold blue]TUI Agent[/bold blue]",
            title_align="left",
            border_style="blue",
        )
        self.console.print(panel)

    def render_help(self) -> None:
        """Display all supported slash commands in a formatted table."""
        table = Table(
            title="Available Commands",
            show_header=True,
            header_style="bold magenta",
        )
        table.add_column("Command", style="cyan", no_wrap=True)
        table.add_column("Description")
        for command, description in COMMANDS.items():
            table.add_row(command, description)
        self.console.print(table)

    def render_tools(self) -> None:
        """Display all currently registered tools in a formatted table."""
        names = self.registry.list_names()
        if not names:
            self.render_notice("No tools registered.")
            return

        table = Table(
            title="Registered Tools",
            show_header=True,
            header_style="bold magenta",
        )
        table.add_column("Tool", style="cyan", no_wrap=True)
        table.add_column("Permission", style="yellow", no_wrap=True)
        table.add_column("Description")
        for name in names:
            definition = self.registry.get(name)
            if definition is not None:
                table.add_row(
                    definition.name,
                    definition.permission.value,
                    definition.description,
                )
        self.console.print(table)

    def prompt_for_approval(self, request: ApprovalRequest) -> bool:
        """Pause spinner, display sensitive tool details (and diff preview), and ask [y/N]."""
        header_lines = [
            f"Tool: {request.tool_name}",
            f"Permission: {request.permission.value}",
        ]
        if request.reason:
            header_lines.append(f"Description: {request.reason}")

        body_parts: list[Text] = []
        if request.preview:
            is_diff = request.preview.startswith(("--- ", "+++ ", "@@ ")) or (
                request.tool_name in ("write_file", "edit_file")
            )
            if "path" in request.arguments:
                header_lines.append(f"Path: {request.arguments['path']}")
            body_parts.append(Text("\n".join(header_lines)))
            if is_diff:
                body_parts.append(Text("\nDiff Preview:", style="bold"))
                body_parts.append(_render_diff_text(request.preview))
            else:
                body_parts.append(Text("\nPreview:", style="bold"))
                body_parts.append(Text(request.preview))
        else:
            args_text = json.dumps(request.arguments, ensure_ascii=False, indent=2)
            header_lines.append(f"Arguments:\n{args_text}")
            body_parts.append(Text("\n".join(header_lines)))

        panel = Panel(
            Group(*body_parts),
            title="[bold yellow]Approval Required[/bold yellow]",
            title_align="left",
            border_style="yellow",
        )

        # 暂停 Thinking 动画避免与终端输入光标冲突，审批结束后再恢复
        active_status = self._active_status
        if active_status is not None:
            active_status.stop()

        try:
            self.console.print(panel)
            try:
                answer = self._input_func(APPROVAL_PROMPT)
            except (KeyboardInterrupt, EOFError):
                self.console.print()
                return False
            return answer.strip().lower() in ("y", "yes")
        finally:
            if active_status is not None:
                active_status.start()

    def render_tool_call(self, tool_call: ToolCall) -> None:
        """Render an outgoing tool invocation transparently in a cyan panel."""
        args_text = json.dumps(tool_call.arguments, ensure_ascii=False)
        panel = Panel(
            Text(f"{tool_call.name}({args_text})"),
            title="[bold cyan]Tool Call[/bold cyan]",
            title_align="left",
            border_style="cyan",
        )
        self.console.print(panel)

    def render_tool_result(self, result: ToolResult) -> None:
        """Render a concise tool execution summary (dim for OK, yellow for Error)."""
        preview = _format_tool_preview(result)
        if result.success:
            title = "[bold dim]Tool Result (OK)[/bold dim]"
            border_style = "dim"
        else:
            title = "[bold yellow]Tool Result (Error)[/bold yellow]"
            border_style = "yellow"

        panel = Panel(
            Text(f"{result.tool_name}: {preview}"),
            title=title,
            title_align="left",
            border_style=border_style,
        )
        self.console.print(panel)

    def render_context_compressed(self, result: CompressionResult) -> None:
        """Render a transparent notice when earlier conversation turns are compressed."""
        mode = " (fallback summary)" if result.used_fallback else ""
        self.render_notice(
            f"Context compressed{mode}: folded {result.compressed_turns} earlier turn(s) "
            f"(~{result.tokens_before} -> ~{result.tokens_after} tokens)."
        )

    def render_context_stats(self) -> None:
        """Display current conversation turn count, estimated tokens, and compression config."""
        estimated = estimate_messages_tokens(self.conversation.messages)
        if self.compressor is not None:
            auto_info = (
                f"enabled (threshold: {self.compressor.max_tokens} tokens, "
                f"keep recent {self.compressor.keep_recent_turns} turn(s))"
            )
        else:
            auto_info = "disabled"

        lines = [
            f"Active turns: {self.conversation.turn_count}",
            f"Earlier summary: {'yes' if self.conversation.summary else 'no'}",
            f"Estimated tokens: ~{estimated}",
            f"Auto-compression: {auto_info}",
        ]
        panel = Panel(
            Text("\n".join(lines)),
            title="[bold blue]Context Status[/bold blue]",
            title_align="left",
            border_style="blue",
        )
        self.console.print(panel)

    def handle_compact_command(self) -> None:
        """Manually compress older conversation turns into a summary."""
        active_compressor = (
            self.compressor if self.compressor is not None else ContextCompressor()
        )
        try:
            with self.console.status(
                "[bold cyan]Compacting context...[/bold cyan]",
                spinner="dots",
            ):
                result = active_compressor.compress(self.conversation, self.client)
        except KeyboardInterrupt:
            self.console.print()
            self.render_notice("Context compaction cancelled.")
            return

        if result.compressed:
            self.render_context_compressed(result)
        else:
            self.render_notice(
                f"Nothing to compact (turns: {self.conversation.turn_count}, "
                f"keeping recent {active_compressor.keep_recent_turns})."
            )

    def render_assistant_reply(self, reply: str) -> None:
        """Render the assistant reply inside a distinct green Markdown panel."""
        body: Markdown | Text = (
            Markdown(reply) if reply.strip() else Text("(empty reply)", style="dim")
        )
        panel = Panel(
            body,
            title="[bold green]Assistant[/bold green]",
            title_align="left",
            border_style="green",
        )
        self.console.print(panel)

    def render_error(self, message: str, *, title: str = "Error") -> None:
        """Render an error message inside a red panel without markup parsing."""
        # 使用 Text 包裹错误信息，避免其中的方括号被 Rich 误解析为样式标记
        panel = Panel(
            Text(message),
            title=f"[bold red]{title}[/bold red]",
            title_align="left",
            border_style="red",
        )
        self.console.print(panel)

    def render_notice(self, message: str) -> None:
        """Render a system or command status notice in yellow."""
        self.console.print(Text(message, style="yellow"))

    def handle_command(self, raw_command: str) -> bool:
        """Handle a slash command. Return False when the user requests to exit."""
        command = raw_command.strip().lower()

        if command == "/help":
            self.render_help()
            return True

        if command == "/tools":
            self.render_tools()
            return True

        if command == "/context":
            self.render_context_stats()
            return True

        if command == "/compact":
            self.handle_compact_command()
            return True

        if command == "/clear":
            cleared_turns = self.conversation.clear()
            self.render_notice(
                f"Conversation cleared ({cleared_turns} turn(s) removed). "
                "System prompt preserved."
            )
            return True

        if command == "/exit":
            self.render_notice("Goodbye!")
            return False

        self.render_notice(
            f"Unknown command: {raw_command.strip()}. "
            "Type /help to see available commands."
        )
        return True

    def handle_user_message(self, user_input: str) -> None:
        """Run one user turn through Agent Loop and render tool events and reply."""
        status = self.console.status(
            "[bold cyan]Thinking...[/bold cyan]",
            spinner="dots",
        )
        try:
            with status:
                self._active_status = status
                reply = self.agent.run(user_input)
        except KeyboardInterrupt:
            self.console.print()
            self.render_notice(
                "Request cancelled. Conversation history was not modified."
            )
            return
        except (LLMError, AgentError) as exc:
            self.render_error(str(exc))
            return
        finally:
            self._active_status = None

        self.render_assistant_reply(reply)

    def run(self) -> int:
        """Run the interactive multi-turn chat loop until exit or EOF."""
        self.render_welcome()

        while True:
            try:
                raw_input = self._input_func(USER_PROMPT)
            except KeyboardInterrupt:
                # 捕获 Ctrl+C，避免直接抛出堆栈退出，允许用户继续输入或主动退出
                self.console.print()
                self.render_notice(
                    "Input cancelled. Type /exit or press Ctrl+D to quit."
                )
                continue
            except EOFError:
                self.console.print()
                self.render_notice("Goodbye!")
                break

            user_input = raw_input.strip()
            if not user_input:
                continue

            if user_input.startswith("/"):
                if not self.handle_command(user_input):
                    break
                continue

            self.handle_user_message(user_input)

        return 0


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the minimal CLI argument parser for the TUI entry point."""
    parser = argparse.ArgumentParser(
        prog="tui-agent",
        description="Interactive terminal AI agent with OpenAI-compatible API.",
    )
    parser.add_argument(
        "--system",
        default=DEFAULT_SYSTEM_PROMPT,
        help="Custom system prompt. Pass an empty string to disable it.",
    )
    parser.add_argument(
        "--workspace",
        default=".",
        help="Workspace root directory for read-only file tools. Defaults to '.'.",
    )
    parser.add_argument(
        "--max-tool-rounds",
        type=int,
        default=DEFAULT_MAX_TOOL_ROUNDS,
        help=(
            f"Maximum tool-calling rounds per turn. "
            f"Defaults to {DEFAULT_MAX_TOOL_ROUNDS}."
        ),
    )
    parser.add_argument(
        "--max-context-tokens",
        type=int,
        default=DEFAULT_MAX_CONTEXT_TOKENS,
        help=(
            f"Estimated token threshold for automatic context compression. "
            f"Defaults to {DEFAULT_MAX_CONTEXT_TOKENS}."
        ),
    )
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    console: Console | None = None,
) -> int:
    """CLI entry point: load configuration, workspace, read-only tools, and launch TUI."""
    args = build_arg_parser().parse_args(argv)
    active_console = console if console is not None else Console()

    try:
        config = load_config()
    except ConfigError as exc:
        panel = Panel(
            Text(str(exc)),
            title="[bold red]Configuration Error[/bold red]",
            title_align="left",
            border_style="red",
        )
        active_console.print(panel)
        return 1

    try:
        workspace = Workspace(args.workspace)
    except WorkspaceError as exc:
        panel = Panel(
            Text(str(exc)),
            title="[bold red]Workspace Error[/bold red]",
            title_align="left",
            border_style="red",
        )
        active_console.print(panel)
        return 1

    permission_manager = PermissionManager()
    registry = ToolRegistry(permission_manager=permission_manager)
    register_readonly_tools(registry, workspace)
    register_write_tools(registry, workspace)
    register_command_tools(registry, workspace)
    client = LLMClient(config)
    conversation = Conversation(system_prompt=args.system)

    try:
        compressor = ContextCompressor(max_tokens=args.max_context_tokens)
        tui = ChatTUI(
            client,
            conversation,
            registry=registry,
            workspace=workspace,
            max_tool_rounds=args.max_tool_rounds,
            compressor=compressor,
            console=active_console,
        )
    except ValueError as exc:
        panel = Panel(
            Text(str(exc)),
            title="[bold red]Configuration Error[/bold red]",
            title_align="left",
            border_style="red",
        )
        active_console.print(panel)
        return 1

    permission_manager.approval_handler = tui.prompt_for_approval
    return tui.run()
