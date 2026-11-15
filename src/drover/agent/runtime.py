"""Runs one agent role on the Qoder Agent SDK with Drover's permission gate applied.

Spec section 6, layers 1 to 3: the agent reaches moomoo's MCP directly with read tools on
its role's allowlist; every other moomoo tool is hidden with `disallowed_tools`, rebuilt
from a fresh tool list on every run; a `PreToolUse` hook denies anything off the allowlist
or with arguments the role forbids; built-in tools are switched off, nothing is loaded
from the host, and the run is cut off at the role's timeout.
"""

import logging
import tempfile
import time
from asyncio import timeout
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from qoder_agent_sdk import (
    AssistantMessage,
    HookContext,
    HookInput,
    HookJSONOutput,
    HookMatcher,
    McpOAuthRequest,
    PermissionResultAllow,
    PermissionResultDeny,
    QoderAgentOptions,
    QoderSDKClient,
    ResultMessage,
    SdkMcpTool,
    TextBlock,
    ToolPermissionContext,
    access_token,
    create_sdk_mcp_server,
)

logger = logging.getLogger(__name__)

MOOMOO_SERVER = "moomoo"
DROVER_SERVER = "drover"
MOOMOO_MCP_URL = "https://mcp.moomoo.com/mcp"

type ArgCheck = Callable[[str, Mapping[str, Any]], str | None]
"""Given a moomoo tool's short name and its arguments, return a reason to deny, or None."""


def _no_arg_check(tool: str, args: Mapping[str, Any]) -> str | None:
    return None


@dataclass(frozen=True)
class AgentRole:
    name: str
    system_prompt: str
    moomoo_tools: frozenset[str]  # short names, e.g. "quote_stock_quote"
    check_args: ArgCheck = _no_arg_check
    max_turns: int = 6
    timeout_s: float = 30.0


@dataclass(frozen=True)
class ToolCall:
    name: str
    args: dict[str, Any]
    denied_because: str | None


@dataclass
class AgentRun:
    tool_calls: list[ToolCall] = field(default_factory=lambda: list[ToolCall]())
    final_text: str = ""
    num_turns: int | None = None
    credits: float | None = None
    duration_s: float = 0.0
    timed_out: bool = False

    def record(self, message: object) -> None:
        """Take the final text, turn count and credits from the SDK's message stream."""
        if isinstance(message, AssistantMessage):
            for block in message.content:
                if isinstance(block, TextBlock):
                    self.final_text = block.text
        elif isinstance(message, ResultMessage):
            self.num_turns = message.num_turns
            self.credits = message.total_credits


def moomoo_tool(short_name: str) -> str:
    return f"mcp__{MOOMOO_SERVER}__{short_name}"


def drover_tool(short_name: str) -> str:
    return f"mcp__{DROVER_SERVER}__{short_name}"


def hidden_moomoo_tools(offered: Iterable[str], allowed: frozenset[str]) -> list[str]:
    """Full names of every offered moomoo tool not on the allowlist."""
    offered_set = set(offered)
    missing = allowed - offered_set
    if missing:
        logger.warning("allowlist names tools moomoo no longer offers: %s", sorted(missing))
    return sorted(moomoo_tool(name) for name in offered_set - allowed)


class PermissionGate:
    """Decides every tool call for one run, and records each decision."""

    def __init__(self, role: AgentRole, output_tools: Iterable[str], run: AgentRun) -> None:
        self._role = role
        self._run = run
        self._allowed = {moomoo_tool(name) for name in role.moomoo_tools} | {
            drover_tool(name) for name in output_tools
        }

    def decide(self, tool_name: str, args: Mapping[str, Any]) -> str | None:
        """Return why the call is denied, or None to allow it."""
        if tool_name not in self._allowed:
            reason = f"{tool_name} is not on the {self._role.name} allowlist"
        elif tool_name.startswith(f"mcp__{MOOMOO_SERVER}__"):
            short_name = tool_name.removeprefix(f"mcp__{MOOMOO_SERVER}__")
            reason = self._role.check_args(short_name, args)
        else:
            reason = None
        self._run.tool_calls.append(ToolCall(tool_name, dict(args), reason))
        if reason:
            logger.info("denied %s: %s", tool_name, reason)
        return reason

    async def pre_tool_use_hook(
        self, hook_input: HookInput, tool_use_id: str | None, context: HookContext
    ) -> HookJSONOutput:
        if hook_input["hook_event_name"] != "PreToolUse":
            return {}
        reason = self.decide(hook_input["tool_name"], hook_input["tool_input"])
        return {
            "hookSpecificOutput": {
                "hookEventName": "PreToolUse",
                "permissionDecision": "deny" if reason else "allow",
                "permissionDecisionReason": reason or "on the allowlist",
            }
        }

    async def can_use_tool(
        self, tool_name: str, tool_input: dict[str, Any], context: ToolPermissionContext
    ) -> PermissionResultAllow | PermissionResultDeny:
        # Only asked if the hook gave no answer; the 15 Nov lockdown test never saw that.
        reason = self.decide(tool_name, tool_input)
        if reason:
            return PermissionResultDeny(message=reason)
        return PermissionResultAllow()


async def _refuse_interactive_oauth(request: McpOAuthRequest) -> None:
    logger.error("moomoo MCP asked for an interactive login; refusing")


async def run_agent(
    role: AgentRole,
    prompt: str,
    *,
    output_tools: list[SdkMcpTool[Any]],
    qoder_token: str,
    moomoo_token: str,
    offered_moomoo_tools: Iterable[str],
) -> AgentRun:
    """Run `role` once on `prompt` and return what happened.

    Args:
        role: The agent's prompt, allowlist and limits.
        prompt: The user message, usually a snapshot built by code.
        output_tools: In-process tools the agent answers through, e.g. submit_decision.
        qoder_token: Qoder personal access token. It is passed in-band and kept out of
            the agent's environment.
        moomoo_token: Current moomoo MCP access token.
        offered_moomoo_tools: Tool names moomoo offers right now, so that any tool it has
            added since the allowlist was written is hidden too.
    """
    run = AgentRun()
    gate = PermissionGate(role, [t.name for t in output_tools], run)
    options = QoderAgentOptions(
        auth=access_token(qoder_token),
        env={"QODER_PERSONAL_ACCESS_TOKEN": None},
        cwd=tempfile.mkdtemp(prefix=f"drover-{role.name}-"),
        system_prompt=role.system_prompt,
        tools=[],
        strict_mcp_config=True,
        setting_sources=[],
        disallowed_tools=hidden_moomoo_tools(offered_moomoo_tools, role.moomoo_tools),
        mcp_servers={
            MOOMOO_SERVER: {
                "type": "http",
                "url": MOOMOO_MCP_URL,
                "headers": {"Authorization": f"Bearer {moomoo_token}"},
            },
            DROVER_SERVER: create_sdk_mcp_server(DROVER_SERVER, tools=output_tools),
        },
        hooks={"PreToolUse": [HookMatcher(matcher=None, hooks=[gate.pre_tool_use_hook])]},
        can_use_tool=gate.can_use_tool,
        on_mcp_oauth_required=_refuse_interactive_oauth,
        max_turns=role.max_turns,
    )
    client = QoderSDKClient(options)
    started = time.monotonic()
    try:
        # The deadline covers start-up too. If it fires mid-start, the SDK closes the
        # half-started CLI itself before re-raising.
        async with timeout(role.timeout_s):
            await client.connect()
            await client.query(prompt)
            async for message in client.receive_response():
                run.record(message)
    except TimeoutError:
        run.timed_out = True
        logger.warning("%s run timed out after %ss", role.name, role.timeout_s)
    finally:
        # Ends the CLI subprocess: stdin EOF, then SIGTERM, then SIGKILL.
        await client.disconnect()
    run.duration_s = time.monotonic() - started
    return run
