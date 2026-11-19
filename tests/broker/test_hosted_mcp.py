import json
from collections.abc import Callable
from pathlib import Path

import httpx
import pytest

from drover.broker.base import BrokerAuthError, BrokerTransportError
from drover.broker.moomoo_auth import MoomooTokenProvider
from drover.broker.moomoo_mcp import HostedMcpCaller

OBTAINED_AT = 1_794_700_000.0
REPLY = {"ret_code": 0, "data": {"ok": True}}


class FakeMcpServer:
    """moomoo's hosted MCP over streamable HTTP, answering with JSON rather than SSE."""

    def __init__(self, *, rejected: set[str]) -> None:
        self.rejected = rejected
        self.bearers: list[str] = []

    def handle(self, request: httpx.Request) -> httpx.Response:
        bearer = request.headers["authorization"].removeprefix("Bearer ")
        self.bearers.append(bearer)
        if bearer in self.rejected:
            return httpx.Response(401, json={"error": "rejected"})
        if request.method != "POST":
            return httpx.Response(405)
        message = json.loads(request.content)
        if "id" not in message:
            return httpx.Response(202)
        result: dict[str, object]
        if message["method"] == "initialize":
            result = {
                "protocolVersion": message["params"]["protocolVersion"],
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "fake-moomoo", "version": "0"},
            }
        elif message["method"] == "tools/list":
            result = {"tools": []}
        else:
            result = {"content": [{"type": "text", "text": json.dumps(REPLY)}], "isError": False}
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": message["id"], "result": result})


@pytest.fixture
def tokens(tmp_path: Path) -> tuple[MoomooTokenProvider, list[httpx.Request]]:
    store = tmp_path / "moomoo_oauth.json"
    store.write_text(
        json.dumps(
            {
                "client_id": "client-1",
                "tokens": {
                    "access_token": "old-access",
                    "refresh_token": "refresh-1",
                    "expires_in": 7200,
                },
                "obtained_at": OBTAINED_AT,
            }
        )
    )
    refreshes: list[httpx.Request] = []

    def refresh(request: httpx.Request) -> httpx.Response:
        refreshes.append(request)
        return httpx.Response(200, json={"access_token": "new-access", "expires_in": 7200})

    provider = MoomooTokenProvider(
        store, clock=lambda: OBTAINED_AT + 60, transport=httpx.MockTransport(refresh)
    )
    return provider, refreshes


async def test_rejected_token_refreshes_and_retries(
    tokens: tuple[MoomooTokenProvider, list[httpx.Request]],
) -> None:
    provider, refreshes = tokens
    server = FakeMcpServer(rejected={"old-access"})
    caller = HostedMcpCaller(provider, transport=httpx.MockTransport(server.handle))

    assert await caller.call("quote_stock_quote", {}) == REPLY
    assert len(refreshes) == 1
    assert server.bearers[0] == "old-access"
    assert set(server.bearers[1:]) == {"new-access"}


async def test_rejected_refreshed_token_is_auth_error(
    tokens: tuple[MoomooTokenProvider, list[httpx.Request]],
) -> None:
    provider, refreshes = tokens
    server = FakeMcpServer(rejected={"old-access", "new-access"})
    caller = HostedMcpCaller(provider, transport=httpx.MockTransport(server.handle))

    with pytest.raises(BrokerAuthError, match="quote_stock_quote"):
        await caller.call("quote_stock_quote", {})

    assert len(refreshes) == 1
    assert server.bearers == ["old-access", "new-access"]


async def test_rejected_order_is_not_resent(
    tokens: tuple[MoomooTokenProvider, list[httpx.Request]],
) -> None:
    """The broker looks a rejected order up by ref; the lookup must use the new token."""
    provider, refreshes = tokens
    server = FakeMcpServer(rejected={"old-access"})
    caller = HostedMcpCaller(provider, transport=httpx.MockTransport(server.handle))

    with pytest.raises(BrokerTransportError) as caught:
        await caller.call("sim_trade_input_order", {})
    lookup = await caller.call("sim_trade_history_order_list", {})

    assert not isinstance(caught.value, BrokerAuthError)
    assert server.bearers == ["old-access", *["new-access"] * (len(server.bearers) - 1)]
    assert lookup == REPLY
    assert len(refreshes) == 1


def _unavailable(request: httpx.Request) -> httpx.Response:
    return httpx.Response(503, json={"error": "unavailable"})


def _unreachable(request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectError("connection refused", request=request)


@pytest.mark.parametrize("handle", [_unavailable, _unreachable])
async def test_other_failures_do_not_refresh(
    tokens: tuple[MoomooTokenProvider, list[httpx.Request]],
    handle: Callable[[httpx.Request], httpx.Response],
) -> None:
    provider, refreshes = tokens
    caller = HostedMcpCaller(provider, transport=httpx.MockTransport(handle))

    with pytest.raises(BrokerTransportError) as caught:
        await caller.call("quote_stock_quote", {})

    assert not isinstance(caught.value, BrokerAuthError)
    assert refreshes == []
