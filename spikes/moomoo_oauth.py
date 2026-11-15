"""Spike: can Drover hold a moomoo MCP login without a person present?

`login` runs the one-time browser OAuth flow (dynamic client registration + PKCE) and
stores the client id and tokens. `check` is the unattended path: no browser, it refreshes
the access token with the stored refresh token and calls a read-only quote tool with it.

The flow is written out by hand rather than through `mcp.client.auth.OAuthClientProvider`,
because that provider replaces the requested scope with every scope the server advertises
(including `trade:write`).

Usage:
    uv run python spikes/moomoo_oauth.py login
    uv run python spikes/moomoo_oauth.py check
"""

import asyncio
import base64
import hashlib
import json
import secrets
import sys
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlencode, urlparse

import httpx
from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client

MCP_URL = "https://mcp.moomoo.com/mcp"
RESOURCE = "https://mcp.moomoo.com"
AUTHORIZE_ENDPOINT = "https://webapi.moomoo.com/oauth2/authorize/confirm"
TOKEN_ENDPOINT = "https://webapi.moomoo.com/oauth2/token"
REGISTRATION_ENDPOINT = "https://webapi.moomoo.com/oauth2/register"
# Read-only market data is all this spike needs. Trade scopes are deliberately not requested.
SCOPE = "quote:read"
CALLBACK_PORT = 8765
REDIRECT_URI = f"http://127.0.0.1:{CALLBACK_PORT}/callback"
CALLBACK_TIMEOUT_S = 300
STORE_PATH = Path.home() / ".config" / "drover" / "moomoo_oauth.json"


def _read_store() -> dict[str, Any]:
    return json.loads(STORE_PATH.read_text()) if STORE_PATH.exists() else {}


def _write_store(record: dict[str, Any]) -> None:
    STORE_PATH.parent.mkdir(parents=True, exist_ok=True)
    STORE_PATH.touch(mode=0o600, exist_ok=True)
    STORE_PATH.chmod(0o600)
    STORE_PATH.write_text(json.dumps(record, indent=2))


def _wait_for_callback(expected_state: str) -> str:
    """Serve the redirect URI until the OAuth redirect arrives; return its code.

    Browsers also send stray requests (favicon, prefetch) to the port, so anything
    that is not the callback with a code or an error is answered 404 and ignored.
    """
    outcome: dict[str, list[str]] = {}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            url = urlparse(self.path)
            params = parse_qs(url.query)
            if url.path != "/callback" or not ("code" in params or "error" in params):
                self.send_response(404)
                self.end_headers()
                return
            outcome.update(params)
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"moomoo login received. You can close this tab.")

        def log_message(self, format: str, *args: object) -> None:
            pass

    deadline = time.monotonic() + CALLBACK_TIMEOUT_S
    with HTTPServer(("127.0.0.1", CALLBACK_PORT), Handler) as server:
        server.timeout = 5
        while not outcome and time.monotonic() < deadline:
            server.handle_request()
    if not outcome:
        raise RuntimeError(f"No OAuth redirect reached {REDIRECT_URI} within {CALLBACK_TIMEOUT_S}s")
    if "error" in outcome:
        raise RuntimeError(f"moomoo refused the login: {outcome}")
    if outcome.get("state", [None])[0] != expected_state:
        raise RuntimeError("OAuth state mismatch; discarding the code")
    return outcome["code"][0]


async def _call_market_state(access_token: str) -> None:
    headers = {"Authorization": f"Bearer {access_token}"}
    async with (
        streamablehttp_client(MCP_URL, headers=headers) as (read, write, _),
        ClientSession(read, write) as session,
    ):
        await session.initialize()
        tools = await session.list_tools()
        print(f"Connected. The server lists {len(tools.tools)} tools for this token.")
        result = await session.call_tool("quote_market_state", {"code_list": ["US.AAPL"]})
        text = getattr(result.content[0], "text", "") if result.content else ""
        print(f"quote_market_state(US.AAPL) -> isError={result.isError}: {text[:200]}")


def _store_tokens(record: dict[str, Any], token_response: dict[str, Any]) -> None:
    previous = record.get("tokens", {})
    if "refresh_token" not in token_response and "refresh_token" in previous:
        token_response["refresh_token"] = previous["refresh_token"]
    record["tokens"] = token_response
    record["obtained_at"] = int(time.time())
    _write_store(record)


def _report(record: dict[str, Any]) -> None:
    tokens = record["tokens"]
    print(
        f"Stored at {STORE_PATH}: granted scope={tokens.get('scope')!r}, "
        f"expires_in={tokens.get('expires_in')}s, has_refresh_token={'refresh_token' in tokens}"
    )


async def login() -> None:
    verifier = secrets.token_urlsafe(64)
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest())
    state = secrets.token_urlsafe(32)

    async with httpx.AsyncClient(timeout=30) as http:
        registration = await http.post(
            REGISTRATION_ENDPOINT,
            json={
                "client_name": "drover",
                "redirect_uris": [REDIRECT_URI],
                "grant_types": ["authorization_code", "refresh_token"],
                "response_types": ["code"],
                "token_endpoint_auth_method": "none",
                "scope": SCOPE,
            },
        )
        registration.raise_for_status()
        client_id = registration.json()["client_id"]

        auth_url = f"{AUTHORIZE_ENDPOINT}?" + urlencode(
            {
                "response_type": "code",
                "client_id": client_id,
                "redirect_uri": REDIRECT_URI,
                "scope": SCOPE,
                "state": state,
                "code_challenge": challenge.decode().rstrip("="),
                "code_challenge_method": "S256",
                "resource": RESOURCE,
            }
        )
        print(f"\nOpen this URL to log in to moomoo (opening it for you):\n{auth_url}\n")
        webbrowser.open(auth_url)
        code = await asyncio.to_thread(_wait_for_callback, state)

        token = await http.post(
            TOKEN_ENDPOINT,
            data={
                "grant_type": "authorization_code",
                "code": code,
                "redirect_uri": REDIRECT_URI,
                "client_id": client_id,
                "code_verifier": verifier,
                "resource": RESOURCE,
            },
        )
    if token.status_code != 200:
        raise SystemExit(f"Code exchange failed: HTTP {token.status_code} {token.text[:300]}")

    record: dict[str, Any] = {"client_id": client_id}
    _store_tokens(record, token.json())
    _report(record)
    await _call_market_state(record["tokens"]["access_token"])


async def check() -> None:
    """Unattended path: refresh with the stored refresh token, then call a tool. No browser."""
    record = _read_store()
    refresh_token = record.get("tokens", {}).get("refresh_token")
    if not refresh_token or "client_id" not in record:
        raise SystemExit(f"No stored refresh token at {STORE_PATH}; run `login` first.")

    async with httpx.AsyncClient(timeout=30) as http:
        response = await http.post(
            TOKEN_ENDPOINT,
            data={
                "grant_type": "refresh_token",
                "refresh_token": refresh_token,
                "client_id": record["client_id"],
                "resource": RESOURCE,
            },
        )
    if response.status_code != 200:
        raise SystemExit(f"Refresh failed: HTTP {response.status_code} {response.text[:300]}")
    token_response = response.json()
    age = int(time.time()) - int(record["obtained_at"])
    rotated = token_response.get("refresh_token") not in (None, refresh_token)
    print(f"Refresh succeeded. Previous token was {age}s old; refresh token rotated: {rotated}")

    _store_tokens(record, token_response)
    _report(record)
    await _call_market_state(record["tokens"]["access_token"])


if __name__ == "__main__":
    commands = {"login": login, "check": check}
    if len(sys.argv) != 2 or sys.argv[1] not in commands:
        raise SystemExit(f"usage: {sys.argv[0]} login|check")
    asyncio.run(commands[sys.argv[1]]())
