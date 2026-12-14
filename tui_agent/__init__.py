"""TUI Agent package."""

from tui_agent.agent import (
    Agent,
    AgentError,
    AgentMaxIterationsError,
    DEFAULT_MAX_TOOL_ROUNDS,
)
from tui_agent.command_tools import register_command_tools, run_workspace_command
from tui_agent.config import APIConfig, ConfigError, load_config, mask_api_key
from tui_agent.conversation import Conversation, DEFAULT_SYSTEM_PROMPT
from tui_agent.llm import (
    LLMAuthError,
    LLMClient,
    LLMError,
    LLMModelNotFoundError,
    LLMResponse,
    LLMResponseError,
    LLMTimeoutError,
    ToolCall,
)
from tui_agent.permissions import (
    ApprovalDecision,
    ApprovalHandler,
    ApprovalRequest,
    PermissionLevel,
    PermissionManager,
)
from tui_agent.readonly_tools import register_readonly_tools
from tui_agent.tools import (
    ToolDefinition,
    ToolError,
    ToolRegistrationError,
    ToolRegistry,
    ToolResult,
)
from tui_agent.tui import ChatTUI
from tui_agent.workspace import Workspace, WorkspaceError
from tui_agent.write_tools import build_unified_diff, register_write_tools

__all__ = [
    "APIConfig",
    "Agent",
    "AgentError",
    "AgentMaxIterationsError",
    "ApprovalDecision",
    "ApprovalHandler",
    "ApprovalRequest",
    "ChatTUI",
    "ConfigError",
    "Conversation",
    "DEFAULT_MAX_TOOL_ROUNDS",
    "DEFAULT_SYSTEM_PROMPT",
    "LLMAuthError",
    "LLMClient",
    "LLMError",
    "LLMModelNotFoundError",
    "LLMResponse",
    "LLMResponseError",
    "LLMTimeoutError",
    "PermissionLevel",
    "PermissionManager",
    "ToolCall",
    "ToolDefinition",
    "ToolError",
    "ToolRegistrationError",
    "ToolRegistry",
    "ToolResult",
    "Workspace",
    "WorkspaceError",
    "build_unified_diff",
    "load_config",
    "mask_api_key",
    "register_command_tools",
    "register_readonly_tools",
    "register_write_tools",
    "run_workspace_command",
]
