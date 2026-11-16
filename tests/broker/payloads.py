"""moomoo MCP replies captured from the paper account on 15 Nov 2026, trimmed to the fields
Drover reads plus a few it ignores."""

from typing import Any

ACCOUNT_ID = "5817449"

ACCOUNT_LIST: dict[str, Any] = {
    "ret_code": 0,
    "ret_msg": "success",
    "data": {
        "accounts": [
            {"account_id": "5817448", "account_title": "JP Stock Paper Trading", "market_id": 16},
            {
                "account_id": "5817449",
                "account_title": "US Margin Account [Paper Trading]",
                "market_id": 100,
            },
        ]
    },
}

CASH_INFO: dict[str, Any] = {
    "ret_code": 0,
    "ret_msg": "success",
    "data": {
        "balance": "1000000",
        "hold": "0",
        "long_mv": "0",
        "max_power_long": "2000000",
        "mv": "0",
        "realized_profit": None,
        "short_mv": "0",
        "total_asset": "1000000",
        "unrealized_profit": None,
    },
}

QUOTES: dict[str, Any] = {
    "ret_code": 0,
    "ret_msg": "success",
    "data": {
        "quote_list": [
            {
                "code": "US.AAPL",
                "name": "Apple",
                "data_date": "2026-11-13",
                "data_time": 1794603600521,
                "last_price": 356.27,
                "open_price": 357.96,
                "high_price": 360.83,
                "low_price": 355.75,
                "prev_close_price": 354.88,
                "volume": 40027467,
                "after_market": {"price": 355.4, "volume": 6197559},
                "sec_status": "NORMAL",
            }
        ]
    },
}

# Newest bar first, as a reminder that the adapter sorts; moomoo itself returned oldest first.
BARS_15M: dict[str, Any] = {
    "ret_code": 0,
    "ret_msg": "success",
    "data": {
        "kline_list": [
            {
                "code": "US.AAPL",
                "time_key": 1794603600000,
                "open_price": 356.04,
                "high_price": 356.94,
                "low_price": 355.75,
                "close_price": 356.27,
                "volume": 9289916,
                "date": 20261113,
            },
            {
                "code": "US.AAPL",
                "time_key": 1794602700000,
                "open_price": 356.66,
                "high_price": 356.67,
                "low_price": 355.88,
                "close_price": 356.03,
                "volume": 1367903,
                "date": 20261113,
            },
        ]
    },
}


def order_item(**overrides: Any) -> dict[str, Any]:
    """One order from `sim_trade_history_order_list`: the $1 AAPL buy placed and cancelled."""
    item: dict[str, Any] = {
        "aux_price": None,
        "avg_fill_price": "0",
        "create_time": "1794746609000000",
        "cum_qty": "0",
        "market": 2,
        "order_id": "3376370",
        "order_trade_time_type": 1,
        "order_type": 1,
        "price": "1",
        "qty": "1",
        "side": 1,
        "status": 5,
        "stock_name": "Apple",
        "symbol": "AAPL",
        "text": "drover fixture capture - cancel",
        "time_in_force": 0,
        "update_time": "1794746614000000",
    }
    item.update(overrides)
    return item


def order_page(items: list[dict[str, Any]], next_key: str = "0") -> dict[str, Any]:
    return {
        "ret_code": 0,
        "ret_msg": "success",
        "data": {"orders": items},
        "pagination": {"has_more": next_key != "0", "next_key": next_key},
    }


PLACED: dict[str, Any] = {"ret_code": 0, "ret_msg": "success", "data": {"order_id": "3376370"}}

BUSINESS_ERROR: dict[str, Any] = {
    "ret_code": -5,
    "ret_msg": "backend business error",
    "error": {"code": "backend_biz_error", "message": "backend business error"},
}

EMPTY_POSITIONS: dict[str, Any] = {"ret_code": 0, "ret_msg": "success", "data": {"positions": []}}

ORDER_BOOK: dict[str, Any] = {
    "ret_code": 0,
    "ret_msg": "success",
    "data": [
        {
            "code": "US.AAPL",
            "books": [
                {
                    "exchange": "NASDAQ",
                    "exchange_data_time_ms": 1794836680862,
                    "bid_list": [
                        {"price": 357.26, "volume": 1},
                        {"price": 357.20, "volume": 23},
                    ],
                    "ask_list": [
                        {"price": 357.44, "volume": 5},
                    ],
                },
                {
                    "exchange": "ARCA",
                    "exchange_data_time_ms": 1794836683191,
                    "bid_list": [
                        {"price": 357.20, "volume": 2},
                    ],
                    "ask_list": [
                        {"price": 357.40, "volume": 9},
                    ],
                },
            ],
        }
    ],
}

NEWS_SEARCH: dict[str, Any] = {
    "ret_code": 0,
    "ret_msg": "success",
    "data": {
        "items": [
            {
                "title": "<b>Apple</b> launches HomeView hub",
                "abstract": "\n",
                "content": (
                    '<p><nnstock stockcode="AAPL">$Apple (AAPL.US)$</nnstock></p>'
                    "<p>Apple unveiled a 7-inch HomeView smart display &amp; speaker at $299.</p>"
                ),
                "publish_time": 1794827816000,
                "source": "MarketWire",
            }
        ]
    },
}

MARKET_SNAPSHOT: dict[str, Any] = {
    "ret_code": 0,
    "ret_msg": "success",
    "data": {
        "snapshot_list": [
            {
                "code": "US.AAPL",
                "pe_ttm_ratio": 39.673,
                "total_market_val": 5_177_380_481_140,
            }
        ]
    },
}

ANALYST_CONSENSUS: dict[str, Any] = {
    "ret_code": 0,
    "ret_msg": "success",
    "data": {
        "average": 357.77,
        "rating": 4,
        "total": 25,
    },
}

ECONOMIC_CALENDAR: dict[str, Any] = {
    "ret_code": 0,
    "ret_msg": "success",
    "data": [
        {
            "event_text": "Initial Jobless Claims",
            "event_time": 1794490200,
            "country": "United States",
            "star": 3,
            "announce": "200K",
            "predictive": "194K",
            "previous": "191K",
        }
    ],
    "pagination": {"has_more": False, "next_key": "-1"},
}
