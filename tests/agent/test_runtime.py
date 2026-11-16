import asyncio
import dataclasses
import json
from collections.abc import AsyncIterator, Mapping
from typing import Any, ClassVar

import pytest
from qoder_agent_sdk import (
    AssistantMessage,
    PermissionResultAllow,
    PermissionResultDeny,
    QoderAgentOptions,
    ResultMessage,
    TextBlock,
    ToolPermissionContext,
)

from drover.agent import runtime
from drover.agent.runtime import (
    DROVER_SERVER,
    AgentRole,
    AgentRun,
    PermissionGate,
    drover_tool,
)


def _deny_big_count(tool: str, args: Mapping[str, Any]) -> str | None:
    return "too many" if args.get("count", 0) > 10 else None


ROLE = AgentRole(
    name="test",
    system_prompt="test prompt",
    allowed_tools=frozenset({"get_market_context", "submit_plan"}),
    check_args=_deny_big_count,
)


@pytest.mark.parametrize(
    ("tool_name", "args", "denied"),
    [
        (drover_tool("get_market_context"), {"count": 5}, False),
        (drover_tool("submit_plan"), {}, False),
        (drover_tool("get_market_context"), {"count": 50}, True),
        (drover_tool("screen_market"), {}, True),
        ("mcp__moomoo__sim_trade_input_order", {}, True),
        ("mcp__moomoo__quote_stock_quote", {}, True),
        ("Bash", {"command": "env"}, True),
    ],
)
def test_gate_decisions(tool_name: str, args: dict[str, Any], denied: bool) -> None:
    run = AgentRun()
    gate = PermissionGate(ROLE, run)

    reason = gate.decide(tool_name, args)

    assert (reason is not None) is denied
    assert run.tool_calls[-1].name == tool_name
    assert run.tool_calls[-1].denied_because == reason
    parsed = json.loads(run.tool_calls_json())
    assert parsed[-1]["name"] == tool_name


def test_run_records_result() -> None:
    run = AgentRun()

    run.record(AssistantMessage(content=[TextBlock("thinking")], model="auto"))
    run.record(AssistantMessage(content=[TextBlock("KEEP")], model="auto"))
    run.record(
        ResultMessage(
            subtype="success",
            duration_ms=5800,
            duration_api_ms=5000,
            is_error=False,
            num_turns=1,
            session_id="s",
            total_credits=0.056,
        )
    )

    assert (run.final_text, run.num_turns, run.credits) == ("KEEP", 1, 0.056)


async def test_callback_denies_off_list() -> None:
    gate = PermissionGate(ROLE, AgentRun())

    denied = await gate.can_use_tool("Bash", {"command": "env"}, ToolPermissionContext())
    allowed = await gate.can_use_tool(
        drover_tool("get_market_context"), {}, ToolPermissionContext()
    )

    assert isinstance(denied, PermissionResultDeny)
    assert isinstance(allowed, PermissionResultAllow)


@pytest.mark.parametrize(
    ("tool_name", "decision"),
    [
        ("mcp__moomoo__trading_order_place", "deny"),
        (drover_tool("get_market_context"), "allow"),
    ],
)
async def test_hook_answers(tool_name: str, decision: str) -> None:
    gate = PermissionGate(ROLE, AgentRun())

    output = await gate.pre_tool_use_hook(
        {
            "hook_event_name": "PreToolUse",
            "tool_name": tool_name,
            "tool_input": {},
            "tool_use_id": "t1",
            "session_id": "s",
            "transcript_path": "",
            "cwd": "",
        },
        "t1",
        {},
    )

    assert output.get("hookSpecificOutput", {}).get("permissionDecision") == decision


class _FakeClient:
    """Stands in for QoderSDKClient: records options and optionally delays startup."""

    connect_delay_s = 0.0
    instances: ClassVar[list["_FakeClient"]] = []

    def __init__(self, options: QoderAgentOptions) -> None:
        self.options = options
        self.disconnected = False
        _FakeClient.instances.append(self)

    async def connect(self) -> None:
        await asyncio.sleep(self.connect_delay_s)

    async def query(self, prompt: str) -> None:
        pass

    async def receive_response(self) -> AsyncIterator[object]:
        yield ResultMessage(
            subtype="success",
            duration_ms=1,
            duration_api_ms=1,
            is_error=False,
            num_turns=1,
            session_id="s",
        )

    async def disconnect(self) -> None:
        self.disconnected = True


@pytest.fixture
def fake_client(monkeypatch: pytest.MonkeyPatch) -> type[_FakeClient]:
    _FakeClient.instances = []
    _FakeClient.connect_delay_s = 0.0
    monkeypatch.setattr(runtime, "QoderSDKClient", _FakeClient)
    return _FakeClient


async def _run(role: AgentRole) -> AgentRun:
    return await runtime.run_agent(role, "snapshot", drover_tools=[], qoder_token="pat")


async def test_mounts_only_drover_mcp_without_broker_tokens(
    fake_client: type[_FakeClient],
) -> None:
    run = await _run(ROLE)

    assert (run.timed_out, run.num_turns) == (False, 1)
    client = fake_client.instances[0]
    assert client.disconnected
    assert isinstance(client.options.mcp_servers, dict)
    assert set(client.options.mcp_servers) == {DROVER_SERVER}
    assert client.options.tools == []
    assert client.options.strict_mcp_config is True


async def test_timeout_covers_startup(fake_client: type[_FakeClient]) -> None:
    fake_client.connect_delay_s = 0.5

    run = await _run(dataclasses.replace(ROLE, timeout_s=0.05))

    assert run.timed_out
    assert run.duration_s < 0.5
    assert fake_client.instances[0].disconnected
