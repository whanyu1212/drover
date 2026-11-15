from typing import Any

import pytest
from pydantic import ValidationError

from drover.core.models import Decision, OrderRequest, OrderSide

BUY: dict[str, Any] = {
    "action": "BUY",
    "symbol": "US.AAPL",
    "qty": 10,
    "order_type": "LIMIT",
    "limit_price": 356.2,
    "confidence": 0.6,
    "reason": "Broke the 20-day high on twice normal volume.",
}


def test_hold_needs_no_qty() -> None:
    decision = Decision.model_validate({**BUY, "action": "HOLD", "qty": 0, "limit_price": None})

    assert decision.action == "HOLD"


@pytest.mark.parametrize(
    "overrides",
    [
        {"qty": 0},
        {"limit_price": None},
        {"confidence": 1.5},
        {"reason": ""},
        {"action": "SHORT"},
    ],
)
def test_rejects_bad_decision(overrides: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        Decision.model_validate({**BUY, **overrides})


@pytest.mark.parametrize(
    "overrides",
    [{"limit_price": 1.005}, {"ref": "x" * 101}, {"qty": 0}],
)
def test_rejects_bad_order_request(overrides: dict[str, Any]) -> None:
    request: dict[str, Any] = {
        "symbol": "US.AAPL",
        "side": OrderSide.BUY,
        "qty": 1,
        "limit_price": 1.0,
        "ref": "evt-1",
    }
    with pytest.raises(ValidationError):
        OrderRequest.model_validate({**request, **overrides})
