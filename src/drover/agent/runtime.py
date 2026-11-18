"""Runs one agent role on the Qoder Agent SDK behind Drover's mediated MCP boundary.

Spec section 6: the agent subprocess holds zero broker tokens and mounts only Drover's own
in-process MCP server (`drover`). Built-in file, shell, web and sub-agent tools are switched
off; nothing is loaded from the host; a `PreToolUse` hook enforces the role's exact tool
allowlist and argument checks; and the run is cut off cleanly at the role's timeout.
"""

import hashlib
import json
import logging
import tempfile
import time
from asyncio import timeout
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, cast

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
from qoder_agent_sdk import __version__ as SDK_VERSION

logger = logging.getLogger(__name__)

DROVER_SERVER = "drover"

type ArgCheck = Callable[[str, Mapping[str, Any]], str | None]
"""Given a `drover` tool's short name and its arguments, return a reason to deny, or None."""


def _no_arg_check(tool: str, args: Mapping[str, Any]) -> str | None:
    return None


@dataclass(frozen=True)
class AgentRole:
    name: str
    system_prompt: str
    allowed_tools: frozenset[str]  # short names on `drover`, e.g. "get_market_context"
    check_args: ArgCheck = _no_arg_check
    max_turns: int = 6
    timeout_s: float = 30.0


# Bounds how much each call stores. Outputs are what the agent saw, including untrusted
# market text and broker error messages: readers must treat them as data, never instructions.
_MAX_TOOL_OUTPUT_CHARS = 16_000


@dataclass
class ToolCall:
    name: str
    args: dict[str, Any]
    denied_because: str | None
    # Filled in once an allowed call returns: what the agent saw and how long it took.
    output: str | None = None
    duration_ms: float | None = None


@dataclass(frozen=True)
class AgentIdentity:
    """What an agent run was given: hashes of its instructions and tools, and the SDK."""

    system_prompt_sha256: str
    tools_sha256: str
    sdk_version: str


def agent_identity(role: AgentRole, tools: Sequence[SdkMcpTool[Any]]) -> AgentIdentity:
    """Hash the system prompt and the tool definitions (name, description, input schema).

    Tools are hashed in the order given, as the agent sees them; JSON keys are sorted so the
    hash depends only on content.
    """
    definitions = [
        {"name": t.name, "description": t.description, "input_schema": t.input_schema}
        for t in tools
    ]
    canonical = json.dumps(definitions, sort_keys=True, separators=(",", ":"), default=str)
    return AgentIdentity(
        system_prompt_sha256=hashlib.sha256(role.system_prompt.encode()).hexdigest(),
        tools_sha256=hashlib.sha256(canonical.encode()).hexdigest(),
        sdk_version=SDK_VERSION,
    )


@dataclass
class AgentRun:
    tool_calls: list[ToolCall] = field(default_factory=lambda: list[ToolCall]())
    final_text: str = ""
    num_turns: int | None = None
    credits: float | None = None
    duration_s: float = 0.0
    timed_out: bool = False
    # The models the run's usage was attributed to (comma-joined), else the model named on
    # the assistant messages; None until either arrives.
    model: str | None = None
    # Set by the caller that built the role and tools, so failed runs carry it too.
    identity: AgentIdentity | None = None

    def record(self, message: object) -> None:
        """Take the final text, model, turn count and credits from the SDK's message stream."""
        if isinstance(message, AssistantMessage):
            self.model = message.model or self.model
            for block in message.content:
                if isinstance(block, TextBlock):
                    self.final_text = block.text
        elif isinstance(message, ResultMessage):
            self.num_turns = message.num_turns
            self.credits = message.total_credits
            if message.model_usage:
                self.model = ",".join(sorted(message.model_usage))

    def record_tool_result(
        self, name: str, args: Mapping[str, Any], output: str, duration_ms: float
    ) -> None:
        """Attach a tool's output and duration to the allowed call it answers."""
        for call in self.tool_calls:
            if (
                call.name == name
                and call.args == args
                and call.denied_because is None
                and call.output is None
            ):
                call.output, call.duration_ms = _bounded(output), duration_ms
                return
        # The permission gate normally records the call first; keep the result regardless.
        self.tool_calls.append(ToolCall(name, dict(args), None, _bounded(output), duration_ms))

    def tool_calls_json(self) -> str:
        """Serialise recorded tool calls for `StateStore.record_agent_run`."""
        return json.dumps(
            [
                {
                    "name": c.name,
                    "args": c.args,
                    "denied_because": c.denied_because,
                    "output": c.output,
                    "duration_ms": c.duration_ms,
                }
                for c in self.tool_calls
            ]
        )


def recording_tools(tools: Sequence[SdkMcpTool[Any]], run: AgentRun) -> list[SdkMcpTool[Any]]:
    """Wrap Drover's tools so each call's output and duration land on `run`."""
    return [_recording_tool(tool, run) for tool in tools]


def _recording_tool(tool: SdkMcpTool[Any], run: AgentRun) -> SdkMcpTool[Any]:
    async def handler(args: dict[str, Any]) -> dict[str, Any]:
        started = time.monotonic()
        try:
            result = await tool.handler(args)
        except Exception as err:
            elapsed = (time.monotonic() - started) * 1000
            run.record_tool_result(
                drover_tool(tool.name), args, f"error: {type(err).__name__}", elapsed
            )
            raise
        run.record_tool_result(
            drover_tool(tool.name), args, _result_text(result), (time.monotonic() - started) * 1000
        )
        return result

    return replace(tool, handler=handler)


def _result_text(result: Mapping[str, Any]) -> str:
    """The text an MCP tool result showed the agent (its text content blocks)."""
    content = result.get("content")
    if not isinstance(content, list):
        return json.dumps(result, default=str)
    texts: list[str] = []
    for raw in cast(list[Any], content):
        if not isinstance(raw, dict):
            continue
        block = cast(dict[str, Any], raw)
        if block.get("type") == "text":
            texts.append(str(block.get("text", "")))
    return "\n".join(texts)


def _bounded(text: str) -> str:
    if len(text) <= _MAX_TOOL_OUTPUT_CHARS:
        return text
    dropped = len(text) - _MAX_TOOL_OUTPUT_CHARS
    return f"{text[:_MAX_TOOL_OUTPUT_CHARS]}…[truncated {dropped} chars]"


def drover_tool(short_name: str) -> str:
    return f"mcp__{DROVER_SERVER}__{short_name}"


class PermissionGate:
    """Decides every tool call for one run, and records each decision."""

    def __init__(self, role: AgentRole, run: AgentRun) -> None:
        self._role = role
        self._run = run
        self._allowed = {drover_tool(name) for name in role.allowed_tools}

    def decide(self, tool_name: str, args: Mapping[str, Any]) -> str | None:
        """Return why the call is denied, or None to allow it."""
        prefix = f"mcp__{DROVER_SERVER}__"
        if tool_name not in self._allowed:
            reason: str | None = f"{tool_name} is not on the {self._role.name} allowlist"
        else:
            short_name = tool_name.removeprefix(prefix)
            reason = self._role.check_args(short_name, args)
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
        # Fallback if the hook gave no answer; the 15 Nov lockdown test never reached it.
        reason = self.decide(tool_name, tool_input)
        if reason:
            return PermissionResultDeny(message=reason)
        return PermissionResultAllow()


async def _refuse_interactive_oauth(request: McpOAuthRequest) -> None:
    logger.error("unexpected MCP OAuth request; refusing")


async def run_agent(
    role: AgentRole,
    prompt: str,
    *,
    drover_tools: Sequence[SdkMcpTool[Any]],
    qoder_token: str,
) -> AgentRun:
    """Run `role` once on `prompt` using only Drover's mediated MCP server.

    Args:
        role: The agent's prompt, allowlist and runtime limits.
        prompt: The user message, normally a snapshot built by code.
        drover_tools: In-process tools served on `drover` (reads + output tool).
        qoder_token: Qoder personal access token, passed in-band and scrubbed from `env`.
    """
    run = AgentRun()
    gate = PermissionGate(role, run)
    options = QoderAgentOptions(
        auth=access_token(qoder_token),
        env={"QODER_PERSONAL_ACCESS_TOKEN": None},
        cwd=tempfile.mkdtemp(prefix=f"drover-{role.name}-"),
        system_prompt=role.system_prompt,
        tools=[],
        strict_mcp_config=True,
        setting_sources=[],
        mcp_servers={
            DROVER_SERVER: create_sdk_mcp_server(
                DROVER_SERVER, tools=recording_tools(drover_tools, run)
            ),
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
