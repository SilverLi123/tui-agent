"""Rich-based Terminal UI for multi-turn chat sessions."""

import argparse
from collections.abc import Callable, Sequence

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from tui_agent.config import ConfigError, load_config
from tui_agent.conversation import Conversation, DEFAULT_SYSTEM_PROMPT
from tui_agent.llm import LLMClient, LLMError

COMMANDS: dict[str, str] = {
    "/help": "Show available commands.",
    "/clear": "Clear conversation history (keeps system prompt).",
    "/exit": "Exit the TUI chat session.",
}
USER_PROMPT = "[bold cyan]You >[/bold cyan] "


class ChatTUI:
    """Interactive terminal chat interface powered by Rich."""

    def __init__(
        self,
        client: LLMClient,
        conversation: Conversation | None = None,
        *,
        console: Console | None = None,
        input_func: Callable[[str], str] | None = None,
    ) -> None:
        self.client = client
        self.conversation = (
            conversation if conversation is not None else Conversation()
        )
        self.console = console if console is not None else Console()
        # 允许在测试中注入自定义输入函数，无需依赖真实终端交互
        self._input_func = input_func if input_func is not None else self.console.input

    def render_welcome(self) -> None:
        """Display the startup banner with active model info (never shows API key)."""
        system_status = (
            "enabled" if self.conversation.system_prompt is not None else "disabled"
        )
        lines = [
            f"Model: {self.client.config.model}",
            f"Base URL: {self.client.config.base_url}",
            f"System Prompt: {system_status}",
            "Commands: /help, /clear, /exit (or press Ctrl+D to quit)",
        ]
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
        """Send a user message with full conversation context and render the result."""
        # 先构造包含当前输入的临时消息列表，调用成功后再写入历史，避免失败污染上下文
        messages = self.conversation.to_messages(pending_user_input=user_input)

        try:
            with self.console.status(
                "[bold cyan]Thinking...[/bold cyan]",
                spinner="dots",
            ):
                reply = self.client.chat(messages)
        except KeyboardInterrupt:
            self.console.print()
            self.render_notice(
                "Request cancelled. Conversation history was not modified."
            )
            return
        except LLMError as exc:
            self.render_error(str(exc))
            return

        self.conversation.add_turn(user_input, reply)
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
        description="Interactive terminal chat with an OpenAI-compatible LLM.",
    )
    parser.add_argument(
        "--system",
        default=DEFAULT_SYSTEM_PROMPT,
        help="Custom system prompt. Pass an empty string to disable it.",
    )
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    console: Console | None = None,
) -> int:
    """CLI entry point: load configuration and launch the Rich TUI."""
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

    client = LLMClient(config)
    conversation = Conversation(system_prompt=args.system)
    tui = ChatTUI(client, conversation, console=active_console)
    return tui.run()
