import asyncio
import json
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs

import httpx
import pytest

from drover.broker.base import BrokerAuthError, BrokerTransportError
from drover.broker.moomoo_auth import MoomooAuthError, MoomooTokenProvider

OBTAINED_AT = 1_794_700_000.0


@pytest.fixture
def store(tmp_path: Path) -> Path:
    path = tmp_path / "moomoo_oauth.json"
    record = {
        "client_id": "client-1",
        "tokens": {
            "access_token": "stored-access",
            "refresh_token": "refresh-1",
            "expires_in": 7200,
        },
        "obtained_at": OBTAINED_AT,
    }
    path.write_text(json.dumps(record))
    return path


def _token_server(reply: httpx.Response, seen: list[dict[str, list[str]]]) -> httpx.MockTransport:
    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(parse_qs(request.content.decode()))
        return reply

    return httpx.MockTransport(handle)


def _refreshed(**extra: Any) -> httpx.Response:
    return httpx.Response(200, json={"access_token": "new-access", "expires_in": 7200, **extra})


async def test_fresh_token_needs_no_refresh(store: Path) -> None:
    seen: list[dict[str, list[str]]] = []
    provider = MoomooTokenProvider(
        store, clock=lambda: OBTAINED_AT + 60, transport=_token_server(_refreshed(), seen)
    )

    assert await provider.access_token() == "stored-access"
    assert seen == []


async def test_refreshes_near_expiry(store: Path) -> None:
    seen: list[dict[str, list[str]]] = []
    provider = MoomooTokenProvider(
        store, clock=lambda: OBTAINED_AT + 7000, transport=_token_server(_refreshed(), seen)
    )
    before = store.read_text()

    assert await provider.access_token() == "new-access"
    assert seen[0]["grant_type"] == ["refresh_token"]
    assert seen[0]["refresh_token"] == ["refresh-1"]
    assert store.read_text() == before  # the refresh token did not rotate


async def test_refreshed_token_is_reused(store: Path) -> None:
    seen: list[dict[str, list[str]]] = []
    now = [OBTAINED_AT + 7000]
    provider = MoomooTokenProvider(
        store, clock=lambda: now[0], transport=_token_server(_refreshed(), seen)
    )

    await provider.access_token()
    now[0] += 3600  # an hour into the new token's two hours
    await provider.access_token()

    assert len(seen) == 1


async def test_concurrent_rejections_share_refresh(store: Path) -> None:
    seen: list[dict[str, list[str]]] = []
    provider = MoomooTokenProvider(
        store, clock=lambda: OBTAINED_AT + 60, transport=_token_server(_refreshed(), seen)
    )
    rejected = await provider.access_token()

    replaced = await asyncio.gather(
        provider.replace_rejected(rejected), provider.replace_rejected(rejected)
    )

    assert replaced == ["new-access", "new-access"]
    assert len(seen) == 1


async def test_rotated_refresh_token_is_stored(store: Path) -> None:
    seen: list[dict[str, list[str]]] = []
    reply = _refreshed(refresh_token="refresh-2")
    provider = MoomooTokenProvider(
        store, clock=lambda: OBTAINED_AT + 7000, transport=_token_server(reply, seen)
    )

    await provider.access_token()

    assert json.loads(store.read_text())["tokens"]["refresh_token"] == "refresh-2"


async def test_failed_refresh_hides_tokens(store: Path) -> None:
    reply = httpx.Response(400, json={"error": "invalid_grant", "refresh_token": "refresh-1"})
    provider = MoomooTokenProvider(
        store, clock=lambda: OBTAINED_AT + 7000, transport=_token_server(reply, [])
    )

    with pytest.raises(MoomooAuthError, match="HTTP 400") as caught:
        await provider.access_token()

    assert "refresh-1" not in str(caught.value)


def test_missing_store_explains_login(tmp_path: Path) -> None:
    with pytest.raises(MoomooAuthError, match="login"):
        MoomooTokenProvider(tmp_path / "absent.json")


@pytest.mark.parametrize(
    "reply",
    [
        httpx.Response(503, json={"error": "unavailable"}),
        httpx.ConnectError("connection refused"),
    ],
)
async def test_transient_refresh_failure_retryable(
    store: Path, reply: httpx.Response | httpx.ConnectError
) -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        if isinstance(reply, httpx.ConnectError):
            raise reply
        return reply

    provider = MoomooTokenProvider(
        store, clock=lambda: OBTAINED_AT + 7000, transport=httpx.MockTransport(handle)
    )

    with pytest.raises(BrokerTransportError) as caught:
        await provider.access_token()

    assert not isinstance(caught.value, BrokerAuthError)
