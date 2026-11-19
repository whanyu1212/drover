"""Unattended moomoo login: keeps a current access token from a stored refresh token.

The one-time browser login that creates the store is `spikes/moomoo_oauth.py login`.
"""

import asyncio
import json
import logging
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx

from drover.broker.base import BrokerAuthError, BrokerTransportError

logger = logging.getLogger(__name__)

TOKEN_ENDPOINT = "https://webapi.moomoo.com/oauth2/token"
RESOURCE = "https://mcp.moomoo.com"
DEFAULT_STORE_PATH = Path.home() / ".config" / "drover" / "moomoo_oauth.json"
# Refresh this long before the access token expires, so a call never carries a dead token.
REFRESH_MARGIN_S = 300


class MoomooAuthError(BrokerAuthError):
    """The moomoo login could not produce an access token."""


class MoomooTokenProvider:
    """Hands out a current moomoo access token, refreshing it when it nears expiry.

    The access token lives in memory only. The store is rewritten only if moomoo ever
    returns a new refresh token (it did not rotate in testing).
    """

    def __init__(
        self,
        store_path: Path = DEFAULT_STORE_PATH,
        clock: Callable[[], float] = time.time,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._store_path = store_path
        self._clock = clock
        self._transport = transport
        self._lock = asyncio.Lock()
        record = self._read_store()
        try:
            tokens: dict[str, Any] = record["tokens"]
            self._client_id: str = record["client_id"]
            self._refresh_token: str = tokens["refresh_token"]
            self._access_token: str = tokens["access_token"]
            self._expires_at: float = float(record["obtained_at"]) + float(tokens["expires_in"])
        except KeyError as err:
            raise MoomooAuthError(f"moomoo login store {store_path} lacks {err}") from err

    async def access_token(self) -> str:
        async with self._lock:
            if self._clock() < self._expires_at - REFRESH_MARGIN_S:
                return self._access_token
            await self._refresh()
            return self._access_token

    async def replace_rejected(self, rejected: str) -> str:
        """Refresh early because moomoo rejected `rejected` before its expiry.

        moomoo revokes a login's earlier access tokens a few minutes after any process
        refreshes it. Callers that saw the same rejection share one refresh: the token is
        refreshed only while it is still the rejected one.

        Args:
            rejected: The access token moomoo answered with 401.

        Returns:
            The current access token.

        Raises:
            MoomooAuthError: moomoo refused the refresh token.
            BrokerTransportError: The refresh failed in transit or on moomoo's side.
        """
        async with self._lock:
            if self._access_token == rejected:
                await self._refresh()
            return self._access_token

    async def _refresh(self) -> None:
        requested_at = self._clock()
        try:
            async with httpx.AsyncClient(timeout=30, transport=self._transport) as http:
                response = await http.post(
                    TOKEN_ENDPOINT,
                    data={
                        "grant_type": "refresh_token",
                        "refresh_token": self._refresh_token,
                        "client_id": self._client_id,
                        "resource": RESOURCE,
                    },
                )
        except httpx.HTTPError as err:
            # The refresh token may still be good; the caller should retry later.
            raise BrokerTransportError(f"moomoo token refresh failed in transit: {err!r}") from err
        if response.status_code >= 500:
            raise BrokerTransportError(f"moomoo token refresh failed: HTTP {response.status_code}")
        if response.status_code != 200:
            # moomoo rejected the credentials: only a new browser login fixes that.
            raise MoomooAuthError(
                f"moomoo token refresh failed: HTTP {response.status_code}; "
                f"run `spikes/moomoo_oauth.py login` if the refresh token has expired"
            )
        tokens: dict[str, Any] = response.json()
        self._access_token = tokens["access_token"]
        self._expires_at = requested_at + float(tokens["expires_in"])
        new_refresh_token = tokens.get("refresh_token")
        if new_refresh_token and new_refresh_token != self._refresh_token:
            self._refresh_token = new_refresh_token
            self._write_refresh_token(new_refresh_token)
            logger.info("moomoo rotated the refresh token; store updated")
        logger.info("moomoo access token refreshed")

    def _read_store(self) -> dict[str, Any]:
        try:
            return json.loads(self._store_path.read_text())
        except FileNotFoundError as err:
            raise MoomooAuthError(
                f"no moomoo login at {self._store_path}; run `spikes/moomoo_oauth.py login`"
            ) from err

    def _write_refresh_token(self, refresh_token: str) -> None:
        record = self._read_store()
        record["tokens"]["refresh_token"] = refresh_token
        self._store_path.write_text(json.dumps(record, indent=2))
        self._store_path.chmod(0o600)
