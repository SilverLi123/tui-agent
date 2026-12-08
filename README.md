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

以下功能正在逐步开发：

- **Terminal UI** — 简洁直观的终端交互体验。
- **Model Agnostic** — 支持 OpenAI 兼容的大模型 API。
- **Agent Loop** — 自主推理、工具调用与多轮任务执行。
- **Tool System** — 文件读取、文件修改及终端命令执行。
- **Workspace Isolation** — 工作目录限制与路径安全检查。
- **Human-in-the-Loop** — 危险操作审批与人工权限控制。
- **Diff Preview** — 透明展示文件修改内容。
- **Context Management** — 多轮上下文管理与自动压缩。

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

> The project is currently under active development.

### Prerequisites

- Python 3.10+
- Git
- Linux / WSL
- An OpenAI-compatible API

### Clone

```bash
git clone https://github.com/SilverLi123/tui-agent.git
cd tui-agent
```

Installation, configuration and usage instructions
will be available after the initial release.

## Roadmap

- [ ] Model configuration and API integration
- [ ] Terminal UI and conversation management
- [ ] Agent Loop and tool calling
- [ ] Workspace isolation and permission system
- [ ] File editing and diff preview
- [ ] Context compression
- [ ] Testing and documentation
- [ ] First release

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
