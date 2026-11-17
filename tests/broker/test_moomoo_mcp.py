import pytest

from drover.broker.base import AccountMismatchError, BrokerApiError, ToolNotAllowedError
from drover.broker.moomoo_mcp import GuardedToolCaller, PaperAccount
from tests.broker import payloads
from tests.broker.recorded import RecordedCaller

ACCOUNT = PaperAccount(acc_id=payloads.ACCOUNT_ID)


@pytest.mark.parametrize(
    "tool",
    [
        "trading_order_place",
        "trading_order_confirm",
        "crypto_account_create_order",
        "account_positions",
        "sim_trade_modify_order",
        "quote_modify_user_security",
    ],
)
async def test_refuses_tool_off_allowlist(tool: str) -> None:
    inner = RecordedCaller({})
    guard = GuardedToolCaller(inner, ACCOUNT)

    with pytest.raises(ToolNotAllowedError, match=tool):
        await guard.call(tool, {})

    assert inner.calls == []


@pytest.mark.parametrize(
    ("tool", "args"),
    [
        ("sim_trade_position_list", {"acc_id": "1", "market": 100}),
        ("sim_trade_position_list", {"acc_id": payloads.ACCOUNT_ID, "market": 1}),
        ("sim_trade_position_list", {"acc_id": payloads.ACCOUNT_ID}),
        ("sim_trade_cash_info", {"acc_id": "1"}),
        ("quote_stock_quote", {"code_list": ["US.AAPL"], "acc_id": payloads.ACCOUNT_ID}),
        ("quote_plate_list", {"plate_class": "INDUSTRY"}),
        ("quote_plate_list", {"market": "HK", "plate_class": "INDUSTRY"}),
        ("quote_plate_list", {"market": 100, "plate_class": "INDUSTRY"}),
        (
            "quote_plate_list",
            {"market": "US", "plate_class": "INDUSTRY", "acc_id": payloads.ACCOUNT_ID},
        ),
    ],
)
async def test_refuses_wrong_account(tool: str, args: dict[str, object]) -> None:
    inner = RecordedCaller({})
    guard = GuardedToolCaller(inner, ACCOUNT)

    with pytest.raises(AccountMismatchError):
        await guard.call(tool, args)

    assert inner.calls == []


async def test_business_error_raises() -> None:
    inner = RecordedCaller({"sim_trade_cancel_order": [payloads.BUSINESS_ERROR]})
    guard = GuardedToolCaller(inner, ACCOUNT)

    with pytest.raises(BrokerApiError) as caught:
        await guard.call(
            "sim_trade_cancel_order",
            {"acc_id": payloads.ACCOUNT_ID, "market": 100, "order_id": "999"},
        )

    assert caught.value.code == -5


async def test_success_passes_through() -> None:
    inner = RecordedCaller({"sim_trade_cash_info": [payloads.CASH_INFO]})
    guard = GuardedToolCaller(inner, ACCOUNT)

    reply = await guard.call("sim_trade_cash_info", {"acc_id": payloads.ACCOUNT_ID})

    assert reply == payloads.CASH_INFO


async def test_quote_plate_list_allows_matching_quote_market() -> None:
    inner = RecordedCaller({"quote_plate_list": [payloads.PLATE_LIST]})
    guard = GuardedToolCaller(inner, ACCOUNT)

    reply = await guard.call("quote_plate_list", {"market": "US", "plate_class": "INDUSTRY"})

    assert reply == payloads.PLATE_LIST
