import asyncio
import dataclasses
from collections.abc import AsyncIterator, Mapping
from typing import Any, ClassVar

import pytest
from qoder_agent_sdk import (
    AssistantMessage,
    PermissionResultAllow,
    PermissionResultDeny,
    ResultMessage,
    TextBlock,
    ToolPermissionContext,
)

from drover.agent import runtime
from drover.agent.runtime import (
    AgentRole,
    AgentRun,
    PermissionGate,
    drover_tool,
    hidden_moomoo_tools,
    moomoo_tool,
)


def _deny_big_num(tool: str, args: Mapping[str, Any]) -> str | None:
    return "too many" if args.get("num", 0) > 10 else None


ROLE = AgentRole(
    name="test",
    system_prompt="",
    moomoo_tools=frozenset({"quote_stock_quote", "quote_cur_kline"}),
    check_args=_deny_big_num,
)


def test_hides_everything_off_allowlist() -> None:
    offered = ["quote_stock_quote", "quote_cur_kline", "sim_trade_input_order", "trading_x"]

    hidden = hidden_moomoo_tools(offered, ROLE.moomoo_tools)

    assert hidden == [moomoo_tool("sim_trade_input_order"), moomoo_tool("trading_x")]


def test_hides_tools_added_later() -> None:
    hidden = hidden_moomoo_tools(["quote_stock_quote", "brand_new_write"], ROLE.moomoo_tools)

    assert moomoo_tool("brand_new_write") in hidden


@pytest.mark.parametrize(
    ("tool_name", "args", "denied"),
    [
        (moomoo_tool("quote_stock_quote"), {}, False),
        (drover_tool("submit_decision"), {}, False),
        (moomoo_tool("sim_trade_input_order"), {}, True),
        (drover_tool("something_else"), {}, True),
        ("Bash", {"command": "env"}, True),
        (moomoo_tool("quote_cur_kline"), {"num": 5}, False),
        (moomoo_tool("quote_cur_kline"), {"num": 50}, True),
    ],
)
def test_gate_decisions(tool_name: str, args: dict[str, Any], denied: bool) -> None:
    run = AgentRun()
    gate = PermissionGate(ROLE, ["submit_decision"], run)

    reason = gate.decide(tool_name, args)

    assert (reason is not None) is denied
    assert run.tool_calls[-1].name == tool_name
    assert run.tool_calls[-1].denied_because == reason


def test_run_records_result() -> None:
    run = AgentRun()

    run.record(AssistantMessage(content=[TextBlock("thinking")], model="auto"))
    run.record(AssistantMessage(content=[TextBlock("HOLD")], model="auto"))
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

    assert (run.final_text, run.num_turns, run.credits) == ("HOLD", 1, 0.056)


async def test_callback_denies_off_list() -> None:
    gate = PermissionGate(ROLE, [], AgentRun())

    denied = await gate.can_use_tool("Bash", {"command": "env"}, ToolPermissionContext())
    allowed = await gate.can_use_tool(moomoo_tool("quote_stock_quote"), {}, ToolPermissionContext())

    assert isinstance(denied, PermissionResultDeny)
    assert isinstance(allowed, PermissionResultAllow)


@pytest.mark.parametrize(
    ("tool_name", "decision"),
    [(moomoo_tool("trading_order_place"), "deny"), (moomoo_tool("quote_stock_quote"), "allow")],
)
async def test_hook_answers(tool_name: str, decision: str) -> None:
    gate = PermissionGate(ROLE, [], AgentRun())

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
    """Stands in for QoderSDKClient: optionally slow to start, then answers once."""

    connect_delay_s = 0.0
    instances: ClassVar[list["_FakeClient"]] = []

    def __init__(self, options: object) -> None:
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
    return await runtime.run_agent(
        role,
        "snapshot",
        output_tools=[],
        qoder_token="pat",
        moomoo_token="token",
        offered_moomoo_tools=["quote_stock_quote"],
    )


async def test_completed_run_disconnects(fake_client: type[_FakeClient]) -> None:
    run = await _run(ROLE)

    assert (run.timed_out, run.num_turns) == (False, 1)
    assert fake_client.instances[0].disconnected


async def test_timeout_covers_startup(fake_client: type[_FakeClient]) -> None:
    fake_client.connect_delay_s = 0.5

    run = await _run(dataclasses.replace(ROLE, timeout_s=0.05))

    assert run.timed_out
    assert run.duration_s < 0.5
    assert fake_client.instances[0].disconnected
