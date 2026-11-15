import pytest
from mcp.types import CallToolResult, TextContent

from drover.broker.base import BrokerApiError, BrokerResponseError
from drover.broker.moomoo_mcp import decode_tool_result


def _result(text: str | None, *, is_error: bool = False) -> CallToolResult:
    content = [TextContent(type="text", text=text)] if text is not None else []
    return CallToolResult(content=content, isError=is_error)  # pyright: ignore[reportArgumentType]


def test_decodes_json_object() -> None:
    reply = decode_tool_result("sim_trade_cash_info", _result('{"ret_code": 0, "data": {}}'))

    assert reply == {"ret_code": 0, "data": {}}


def test_mcp_error_raises_api_error() -> None:
    with pytest.raises(BrokerApiError, match="unauthorised"):
        decode_tool_result("quote_stock_quote", _result("unauthorised", is_error=True))


@pytest.mark.parametrize("text", [None, "not json", "[1, 2]"])
def test_unusable_reply_raises(text: str | None) -> None:
    with pytest.raises(BrokerResponseError, match="quote_stock_quote"):
        decode_tool_result("quote_stock_quote", _result(text))
