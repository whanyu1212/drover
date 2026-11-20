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

# Captured after the close on 19 Nov 2026, all fields kept: one held position and one closed
# during the session. moomoo keeps listing a closed position with zero quantity, cost and value.
POSITIONS: dict[str, Any] = {
    "ret_code": 0,
    "ret_msg": "success",
    "data": {
        "positions": [
            {
                "buy_avg_price": "0",
                "cost_price": "0",
                "cur_price": "1295.86",
                "market": 100,
                "mv": "0",
                "profit": "-201.275",
                "profit_ratio": "0",
                "pstn_id": "724076",
                "pstn_type": 0,
                "qty": "0",
                "qty_avbl": "0",
                "realized_profit": None,
                "stock_name": "Monolithic Power Systems",
                "symbol": "MPWR",
                "today_buy_avg_price": None,
                "today_buy_qty": None,
                "today_buy_turnover": None,
                "today_profit": None,
                "today_sell_avg_price": None,
                "today_sell_qty": None,
                "today_sell_turnover": None,
                "today_turnover": "-201.275",
                "unrealized_profit": None,
            },
            {
                "buy_avg_price": "86.36",
                "cost_price": "86.36",
                "cur_price": "86",
                "market": 100,
                "mv": "19780",
                "profit": "-82.8",
                "profit_ratio": "-0.41685965724872626",
                "pstn_id": "724239",
                "pstn_type": 0,
                "qty": "230",
                "qty_avbl": "230",
                "realized_profit": None,
                "stock_name": "PDD Holdings",
                "symbol": "PDD",
                "today_buy_avg_price": None,
                "today_buy_qty": None,
                "today_buy_turnover": None,
                "today_profit": None,
                "today_sell_avg_price": None,
                "today_sell_qty": None,
                "today_sell_turnover": None,
                "today_turnover": "-473.19",
                "unrealized_profit": None,
            },
        ]
    },
}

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
                "name": "Apple",
                "last_price": 356.27,
                "prev_close_price": 354.88,
                "open_price": 357.96,
                "high_price": 360.83,
                "low_price": 355.75,
                "volume": 40027467,
                "turnover": 14_290_000_000.0,
                "amplitude": 1.43,
                "volume_ratio": 1.32,
                "turnover_rate": 0.28,
                "pe_ttm_ratio": 39.673,
                "total_market_val": 5_177_380_481_140,
                "sec_status": "NORMAL",
                "suspension": False,
                "equity_valid": True,
                "pre_price": 358.10,
                "pre_change_rate": 0.907,
                "pre_high_price": 359.0,
                "pre_low_price": 356.5,
                "pre_turnover": 120_000_000.0,
                "pre_amplitude": 0.70,
                "pre_volume": 335_000,
            }
        ]
    },
}

PLATE_LIST: dict[str, Any] = {
    "ret_code": 0,
    "ret_msg": "success",
    "data": {
        "plate_list": [
            {"code": "US.LIST2431", "plate_id": "LIST2431", "plate_name": "Internet Retail"},
            {"code": "US.LIST2511", "plate_id": "LIST2511", "plate_name": "Real Estate"},
        ]
    },
}

PLATE_QUOTES: dict[str, Any] = {
    "ret_code": 0,
    "ret_msg": "success",
    "data": {
        "quote_list": [
            {
                "code": "US.LIST2511",
                "name": "Real Estate",
                "data_time": 1794862800000,
                "last_price": 665.94,
                "prev_close_price": 668.41,
                "open_price": 670.01,
                "high_price": 674.06,
                "low_price": 665.83,
                "volume": 2030235,
                "turnover": 57_360_581,
                "amplitude": 1.23,
            },
            {
                "code": "US.LIST2431",
                "name": "Internet Retail",
                "data_time": 1794862800000,
                "last_price": 918.0,
                "prev_close_price": 900.0,
                "open_price": 902.0,
                "high_price": 920.0,
                "low_price": 901.0,
                "volume": 50_000_000,
                "turnover": 9_500_000_000,
                "amplitude": 2.11,
            },
        ]
    },
}

PLATE_STOCK: dict[str, Any] = {
    "ret_code": 0,
    "ret_msg": "success",
    "data": {
        "stock_list": [
            {"code": "US.LIST_ETF", "stock_name": "Retail ETF", "stock_type": "ETF"},
            {"code": "AMZN", "stock_name": "Amazon", "stock_type": "STOCK"},
            {"code": "US.BABA", "stock_name": "Alibaba", "stock_type": "STOCK"},
            {"code": "US.SE", "stock_name": "Sea", "stock_type": "STOCK"},
        ]
    },
    "pagination": {"has_more": False, "next_key": "-1", "total": 4},
}


def stock_screen_item(
    code: str = "US.NVDA",
    name: str = "NVIDIA",
    *,
    last_price_milli: str = "156140",
    mktcap_milli: str = "3762974000000000",
    chg_1d_milli: str = "-4120",
    chg_20d_milli: str | None = "-28075",
    amp_1d_milli: str = "5029",
    turnover_1d_milli: str = "52655360927000",
    turnover_20d_sum_milli: str = "799872280897000",
) -> dict[str, Any]:
    results: list[dict[str, Any]] = [
        {
            "basic_property_result": {
                "property": {"name": 1102},
                "res": {"result_type": 3, "sval": name},
                "value": name,
            }
        },
        {
            "simple_property_result": {
                "value": last_price_milli,
                "property": {"name": 2201},
                "res": {"result_type": 2, "ival": last_price_milli},
            }
        },
        {
            "simple_property_result": {
                "value": mktcap_milli,
                "property": {"name": 2301},
                "res": {"result_type": 2, "ival": mktcap_milli},
            }
        },
        {
            "cumulative_property_result": {
                "value": chg_1d_milli,
                "property": {"name": 3102, "days": 1, "period_average": 0},
                "res": {"result_type": 2, "ival": chg_1d_milli},
            }
        },
        {
            "cumulative_property_result": {
                "value": chg_20d_milli,
                "property": {"name": 3102, "days": 20, "period_average": 0},
                "res": {"result_type": 2, "ival": chg_20d_milli},
            }
        },
        {
            "cumulative_property_result": {
                "value": amp_1d_milli,
                "property": {"name": 3103, "days": 1, "period_average": 0},
                "res": {"result_type": 2, "ival": amp_1d_milli},
            }
        },
        {
            "cumulative_property_result": {
                "value": turnover_1d_milli,
                "property": {"name": 3105, "days": 1, "period_average": 0},
                "res": {"result_type": 2, "ival": turnover_1d_milli},
            }
        },
        {
            "cumulative_property_result": {
                "value": turnover_20d_sum_milli,
                "property": {"name": 3105, "days": 20, "period_average": 1},
                "res": {"result_type": 2, "ival": turnover_20d_sum_milli},
            }
        },
    ]
    return {"code": code, "name": name, "results": results}


def stock_screen_page(
    items: list[dict[str, Any]], *, has_more: bool = False, next_key: str = "-1"
) -> dict[str, Any]:
    return {
        "ret_code": 0,
        "ret_msg": "success",
        "data": {"items": items},
        "pagination": {"has_more": has_more, "next_key": next_key, "total": len(items)},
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

HISTORY_KLINE_DAY: dict[str, Any] = {
    "ret_code": 0,
    "ret_msg": "success",
    "data": {
        "kline_list": [
            {
                "date": 20261113,
                "time_key": 1794546000000,
                "open": 169.905,
                "high": 170.0,
                "low": 158.39,
                "close": 162.85,
                "volume": 365796552,
            },
            {
                "date": 20261116,
                "time_key": 1794805200000,
                "open": 159.015,
                "high": 163.2,
                "low": 155.01,
                "close": 156.14,
                "volume": 333822062,
            },
        ]
    },
    "pagination": {"has_more": False},
}


def history_kline_item(
    *,
    time_key_ms: int,
    open_px: float = 156.0,
    high_px: float = 156.5,
    low_px: float = 155.5,
    close_px: float = 156.2,
    volume: int = 1_000_000,
) -> dict[str, Any]:
    return {
        "time_key": time_key_ms,
        "open": open_px,
        "high": high_px,
        "low": low_px,
        "close": close_px,
        "volume": volume,
    }


def history_kline_page(items: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "ret_code": 0,
        "ret_msg": "success",
        "data": {"kline_list": items},
        "pagination": {"has_more": False},
    }
