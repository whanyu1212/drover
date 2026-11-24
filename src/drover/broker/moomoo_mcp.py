"""Calls to moomoo's hosted MCP server, behind Drover's exact-name allowlist.

Only Drover's Python core and `MoomooBroker` hold a moomoo token or call this client (spec
section 6): agents never reach moomoo directly. Every call must name a tool in `ALLOWED_TOOLS`,
and every account-scoped call must name the configured paper account. Real-money `trading_*`
and `crypto_*` tools can never be reached from here.
"""

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import timedelta
from http import HTTPStatus
from typing import Any, Protocol, cast

import httpx
from mcp import ClientSession, McpError
from mcp.client.streamable_http import streamable_http_client
from mcp.types import CallToolResult

from drover.broker.base import (
    AccountMismatchError,
    BrokerApiError,
    BrokerResponseError,
    BrokerTransportError,
    ToolNotAllowedError,
)
from drover.broker.moomoo_auth import MoomooAuthError, MoomooTokenProvider

logger = logging.getLogger(__name__)

MCP_URL = "https://mcp.moomoo.com/mcp"
US_MARGIN_MARKET = 100

# Which account fields each allowed tool takes. moomoo does not reject an unknown account id
# (a wrong id returns an empty position list), so the guard checks them itself.
_ACCOUNT_FIELDS: dict[str, tuple[str, ...]] = {
    "quote_stock_quote": (),
    "quote_market_snapshot": (),
    "quote_cur_kline": (),
    "quote_history_kline": (),
    "quote_order_book": (),
    "quote_market_state": (),
    "quote_research_analyst_consensus": (),
    "quote_economic_calendar_hot": (),
    "quote_stock_screen": (),
    "quote_plate_list": (),
    "quote_plate_stock": (),
    "news_search": (),
    "sim_trade_account_list": (),
    "sim_trade_cash_info": ("acc_id",),
    "sim_trade_position_list": ("acc_id", "market"),
    "sim_trade_history_order_list": ("acc_id", "market"),
    "sim_trade_input_order": ("acc_id", "market"),
    "sim_trade_cancel_order": ("acc_id", "market"),
}
ALLOWED_TOOLS = frozenset(_ACCOUNT_FIELDS)
# Not resent after a rejected token: the 401 is matched anywhere in the session's errors, so
# it cannot prove the order was not placed. The broker looks the order up by ref instead.
_NEVER_RESENT = frozenset({"sim_trade_input_order"})
_QUOTE_MARKET_TOOLS = frozenset({"quote_plate_list"})
_QUOTE_MARKET_BY_ACCOUNT_MARKET: dict[int, str] = {US_MARGIN_MARKET: "US"}
_MUTATING_TOOLS = frozenset({"sim_trade_input_order", "sim_trade_cancel_order"})
_RATE_LIMIT_CODE = -11
_RATE_LIMIT_RETRY_DELAYS_S: tuple[float, ...] = (5.0, 10.0, 15.0)


@dataclass(frozen=True)
class PaperAccount:
    acc_id: str
    market: int = US_MARGIN_MARKET


class McpToolCaller(Protocol):
    async def call(self, tool: str, args: Mapping[str, Any]) -> dict[str, Any]:
        """Call one MCP tool and return its decoded JSON reply."""
        ...


class HostedMcpCaller:
    """Calls moomoo's hosted MCP over streamable HTTP, one short session per call.

    A session per call costs a handshake but keeps no connection state across tasks or
    token refreshes, which keeps failure handling simple at Drover's call rate.

    moomoo revokes an access token a few minutes after another process refreshes the same
    login. A call rejected with 401 refreshes the token and is retried once; a 401 on the
    retry means the login itself is gone. Order placement is not retried here: its caller
    looks the order up by ref, using the refreshed token.
    """

    def __init__(
        self,
        tokens: MoomooTokenProvider,
        url: str = MCP_URL,
        timeout_s: float = 15.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._tokens = tokens
        self._url = url
        self._timeout_s = timeout_s
        self._transport = transport

    async def call(self, tool: str, args: Mapping[str, Any]) -> dict[str, Any]:
        async def call_tool(session: ClientSession) -> CallToolResult:
            return await session.call_tool(tool, dict(args))

        return decode_tool_result(tool, await self._in_session(tool, call_tool))

    async def _in_session[T](
        self, tool: str, operation: Callable[[ClientSession], Awaitable[T]]
    ) -> T:
        token = await self._tokens.access_token()
        try:
            return await self._attempt(tool, operation, token)
        except _TokenRejectedError as err:
            logger.warning("moomoo rejected the access token during %s; refreshing it", tool)
            token = await self._tokens.replace_rejected(token)
            if tool in _NEVER_RESENT:
                raise BrokerTransportError(
                    f"{tool}: moomoo rejected the access token; refreshed it without resending"
                ) from err
        try:
            return await self._attempt(tool, operation, token)
        except _TokenRejectedError as err:
            raise MoomooAuthError(
                f"moomoo rejected a just-refreshed access token during {tool}; "
                "run `spikes/moomoo_oauth.py login` if the login has been revoked"
            ) from err

    async def _attempt[T](
        self, label: str, operation: Callable[[ClientSession], Awaitable[T]], token: str
    ) -> T:
        headers = {"Authorization": f"Bearer {token}"}
        try:
            async with asyncio.timeout(self._timeout_s):
                async with (
                    httpx.AsyncClient(
                        headers=headers, timeout=self._timeout_s, transport=self._transport
                    ) as http,
                    # moomoo answers the session DELETE with a 404, so skip it.
                    streamable_http_client(
                        self._url, http_client=http, terminate_on_close=False
                    ) as (read, write, _),
                    ClientSession(
                        read, write, read_timeout_seconds=timedelta(seconds=self._timeout_s)
                    ) as session,
                ):
                    await session.initialize()
                    return await operation(session)
        except TimeoutError as err:
            raise BrokerTransportError(f"{label} timed out after {self._timeout_s}s") from err
        except (httpx.HTTPError, McpError, ExceptionGroup) as err:
            if _is_unauthorized(err):
                raise _TokenRejectedError(label) from err
            raise BrokerTransportError(f"{label} failed in transit: {err!r}") from err


class _TokenRejectedError(Exception):
    """moomoo answered 401 to an access token it issued, before the token's expiry."""


def _is_unauthorized(err: BaseException) -> bool:
    """Whether moomoo's HTTP 401 is behind `err`, possibly inside an exception group."""
    if isinstance(err, httpx.HTTPStatusError):
        return err.response.status_code == HTTPStatus.UNAUTHORIZED
    if isinstance(err, BaseExceptionGroup):
        group = cast(BaseExceptionGroup[BaseException], err)
        return any(_is_unauthorized(inner) for inner in group.exceptions)
    return False


def decode_tool_result(tool: str, result: CallToolResult) -> dict[str, Any]:
    """Turn an MCP tool result into moomoo's JSON reply object."""
    text = getattr(result.content[0], "text", None) if result.content else None
    if result.isError:
        raise BrokerApiError(tool, None, (text or "")[:200])
    if text is None:
        raise BrokerResponseError(f"{tool} returned no text content")
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as err:
        raise BrokerResponseError(f"{tool} returned non-JSON: {text[:200]!r}") from err
    if not isinstance(payload, dict):
        raise BrokerResponseError(f"{tool} returned {type(payload).__name__}, not an object")
    return payload  # pyright: ignore[reportUnknownVariableType]


class GuardedToolCaller:
    """Enforces the allowlist and the paper account, and turns moomoo errors into raises.

    moomoo reports failures as a non-zero `ret_code` in a normal reply, not as an MCP error.
    """

    def __init__(
        self,
        inner: McpToolCaller,
        account: PaperAccount,
        *,
        rate_limit_delays: Sequence[float] = _RATE_LIMIT_RETRY_DELAYS_S,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._inner = inner
        self._account = account
        self._rate_limit_delays = tuple(rate_limit_delays)
        self._sleep = sleep

    @property
    def account(self) -> PaperAccount:
        return self._account

    async def call(self, tool: str, args: Mapping[str, Any]) -> dict[str, Any]:
        account_fields = _ACCOUNT_FIELDS.get(tool)
        if account_fields is None:
            raise ToolNotAllowedError(f"{tool} is not on Drover's broker allowlist")
        self._check_account(tool, account_fields, args)
        attempt = 0
        while True:
            payload = await self._inner.call(tool, args)
            ret_code = payload.get("ret_code")
            if ret_code == 0:
                return payload
            if (
                ret_code == _RATE_LIMIT_CODE
                and tool not in _MUTATING_TOOLS
                and attempt < len(self._rate_limit_delays)
            ):
                delay = self._rate_limit_delays[attempt]
                logger.warning(
                    "%s hit moomoo rate limit (code=%d); retrying in %.1fs (%d/%d)",
                    tool,
                    ret_code,
                    delay,
                    attempt + 1,
                    len(self._rate_limit_delays),
                )
                await self._sleep(delay)
                attempt += 1
                continue
            raise BrokerApiError(tool, ret_code, str(payload.get("ret_msg", "")))

    def _check_account(
        self, tool: str, account_fields: tuple[str, ...], args: Mapping[str, Any]
    ) -> None:
        if "acc_id" in account_fields:
            if args.get("acc_id") != self._account.acc_id:
                raise AccountMismatchError(
                    f"{tool} acc_id={args.get('acc_id')!r}, expected {self._account.acc_id!r}"
                )
        elif "acc_id" in args:
            raise AccountMismatchError(f"{tool} does not take acc_id")

        if "market" in account_fields:
            if args.get("market") != self._account.market:
                raise AccountMismatchError(
                    f"{tool} market={args.get('market')!r}, expected {self._account.market!r}"
                )
        elif tool in _QUOTE_MARKET_TOOLS:
            expected_quote_market = _QUOTE_MARKET_BY_ACCOUNT_MARKET.get(self._account.market)
            if expected_quote_market is None or args.get("market") != expected_quote_market:
                raise AccountMismatchError(
                    f"{tool} market={args.get('market')!r}, expected {expected_quote_market!r}"
                )
        elif "market" in args:
            raise AccountMismatchError(f"{tool} does not take market")
