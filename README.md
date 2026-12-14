<div align="center">

# TUI Agent

**A lightweight, transparent and extensible terminal AI agent.**

轻量 · 透明 · 可控

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Platform](https://img.shields.io/badge/Platform-Linux%20%7C%20WSL-FCC624?logo=linux&logoColor=black)
![Status](https://img.shields.io/badge/Status-In%20Development-orange)
![PRs](https://img.shields.io/badge/PRs-Welcome-brightgreen)

</div>

## Overview

TUI Agent 是一个基于 Python 构建的轻量级终端 AI Agent，
旨在提供透明、可控且易于扩展的智能体交互体验。

项目采用简洁的架构，从底层实现大模型调用、Agent Loop、
工具执行、上下文管理与权限控制，让 Agent 的每一步行为
都可以被观察、理解和审查。

## Features

- **Terminal UI** — 基于 Rich 的终端交互界面，清晰区分用户输入、工具调用、Diff 预览、模型回复与错误信息。
- **Model Agnostic** — 支持任意 OpenAI 兼容 Chat Completions API（如 OpenAI、DeepSeek、Ollama 等）。
- **Agent Loop & Function Calling** — 结构化 `tool_calls` 协议解析、白名单 `ToolRegistry` 与多轮工具调用循环。
- **Tool System** — 内置只读工具（`list_files`、`read_file`）、文件编辑工具（`write_file`、`edit_file`）及受控命令执行工具（`run_command`）。
- **Workspace Isolation** — 严格限制在工作目录内，防御路径穿越、符号链接逃逸，并默认拦截 `.env`、`*.key`、`.git/` 等敏感路径。
- **Human-in-the-Loop** — 敏感工具默认拒绝，执行前在终端暂停并请求 `[y/N]` 人工确认。
- **Diff Preview** — 文件写入或编辑前在审批面板中展示彩色 unified diff，经确认后才落盘。
- **Context Management** — 模型无关的 token 估算、滑动窗口与自动/手动摘要压缩（`/context`、`/compact`）。

## Architecture

```mermaid
flowchart TD
    A[User] <--> B[Terminal UI]
    B <--> C[Agent Loop]
    C <--> D[LLM API]
    C <--> E[Context Manager]
    C <--> F[Tool System]
    F --> G[Permission Control]
    G --> H[Workspace]
```

## Quick Start

### Prerequisites

- Python 3.10+
- Git
- Linux / WSL
- An OpenAI-compatible API

### Installation

```bash
git clone https://github.com/SilverLi123/tui-agent.git
cd tui-agent
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
```

### Configuration

Copy `.env.example` to `.env` and fill in your credentials (`.env` is ignored by Git):

```bash
cp .env.example .env
```

```env
BASE_URL=https://api.openai.com/v1
API_KEY=your-api-key-here
MODEL=gpt-4o-mini
```

Environment variables override `.env` values when both are set.

### Usage

```bash
# Start interactive TUI in the current directory
.venv/bin/tui-agent

# Or run as a Python module with custom options
.venv/bin/python -m tui_agent \
  --workspace /path/to/project \
  --max-tool-rounds 5 \
  --max-context-tokens 6000 \
  --system "You are a concise Python coding assistant."
```

Built-in slash commands:
- `/help` — Show available commands
- `/tools` — List registered tools and their permission levels
- `/context` — Show active turn count, estimated tokens, and compression config
- `/compact` — Manually summarize older conversation turns
- `/clear` — Clear conversation history and summary (keeps system prompt)
- `/exit` — Exit the session (or press `Ctrl+D`)

### Running Tests

All 193 unit tests run completely offline without real network calls or API quota:

```bash
.venv/bin/pytest -v
# If your shell sources external Python plugins (e.g., ROS2), disable plugin autoload:
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/pytest -v
```

## Architecture Docs

Detailed module-by-module design notes and Mermaid diagrams are available under [`docs/architecture/`](docs/architecture/):

- [Unit 1: API Configuration & Security Validation](docs/architecture/unit1-config.md)
- [Unit 2: OpenAI-Compatible LLM Client](docs/architecture/unit2-llm-client.md)
- [Unit 3: Multi-Turn Conversation & Rich TUI](docs/architecture/unit3-conversation.md)
- [Unit 4: Function Calling, Tool Registry & Agent Loop](docs/architecture/unit4-function-calling.md)
- [Unit 5: Workspace Isolation, Read-Only Tools & TUI Integration](docs/architecture/unit5-workspace-and-tui.md)
- [Unit 6: Permission Control & Human-in-the-Loop Approval](docs/architecture/unit6-permissions.md)
- [Unit 7–8: File Editing (Diff Preview) & Controlled Shell Execution](docs/architecture/unit7-8-write-and-command.md)
- [Unit 9: Context Management & Compression](docs/architecture/unit9-context-compression.md)

## Roadmap

- [x] Model configuration and API integration
- [x] Terminal UI and conversation management
- [x] Agent Loop and tool calling
- [x] Workspace isolation and permission system
- [x] File editing and diff preview
- [x] Controlled shell command execution
- [x] Context compression
- [x] Testing and documentation
- [ ] First release (`v0.1.0`)

## Design Principles

- **Simplicity** — Keep the architecture minimal and understandable.
- **Transparency** — Make every tool call and modification observable.
- **Safety** — Require human approval for sensitive operations.
- **Extensibility** — Add capabilities without unnecessary complexity.

## Development

This project follows an incremental development workflow,
with each feature independently implemented, reviewed and tested.

See [AGENTS.md](AGENTS.md) for development guidelines.

## Acknowledgements

Inspired by modern coding agents such as Claude Code,
Codex and Google Antigravity.

<div align="center">

**Understand the agent. Control the agent. Build your own agent.**

</div>
