"""Spike: can a Qoder agent reach the moomoo MCP with Drover's stored login, unattended?

Reads the token stored by `moomoo_oauth.py`, hands it to the Qoder runtime as a bearer
header on the moomoo HTTP MCP server, and asks for one quote. Every tool except two
read-only quote tools is denied, and an MCP OAuth prompt is refused instead of answered,
so the run fails loudly rather than waiting for a person.

Usage (after `moomoo_oauth.py login`, with QODER_PERSONAL_ACCESS_TOKEN in the environment):
    uv run --env-file .env python spikes/qoder_mcp_probe.py
"""

import asyncio
import json
import time
from pathlib import Path
from typing import Any

from qoder_agent_sdk import (
    PermissionResultAllow,
    PermissionResultDeny,
    QoderAgentOptions,
    ToolPermissionContext,
    access_token_from_env,
    query,
)

MCP_URL = "https://mcp.moomoo.com/mcp"
STORE_PATH = Path.home() / ".config" / "drover" / "moomoo_oauth.json"
ALLOWED_MOOMOO_TOOLS = {"quote_market_state", "quote_stock_quote"}

PROMPT = (
    "Use the moomoo tools to get the market state and the last price of US.AAPL. "
    "Reply with one line: symbol, market state, last price."
)


def _load_access_token() -> str:
    record = json.loads(STORE_PATH.read_text())
    age = int(time.time()) - int(record["obtained_at"])
    expires_in = record["tokens"].get("expires_in")
    print(f"Using stored moomoo access token: {age}s old, expires_in={expires_in}s")
    return record["tokens"]["access_token"]


async def _allow_only_quote_tools(
    tool_name: str, tool_input: dict[str, Any], context: ToolPermissionContext
) -> PermissionResultAllow | PermissionResultDeny:
    # MCP tool names arrive prefixed with the server name; match on the moomoo tool's own name.
    allowed = "moomoo" in tool_name and tool_name.rsplit("__", 1)[-1] in ALLOWED_MOOMOO_TOOLS
    print(f"  tool request: {tool_name} -> {'ALLOW' if allowed else 'DENY'}")
    if allowed:
        return PermissionResultAllow()
    return PermissionResultDeny(message=f"{tool_name} is not on the Drover allowlist")


async def _refuse_interactive_oauth(request: dict[str, Any]) -> None:
    print(f"  MCP asked for interactive OAuth ({request.get('server_name')}); refusing.")
    return None


async def main() -> None:
    options = QoderAgentOptions(
        auth=access_token_from_env(),
        mcp_servers={
            "moomoo": {
                "type": "http",
                "url": MCP_URL,
                "headers": {"Authorization": f"Bearer {_load_access_token()}"},
            }
        },
        can_use_tool=_allow_only_quote_tools,
        on_mcp_oauth_required=_refuse_interactive_oauth,
        setting_sources=[],
        max_turns=4,
    )
    started = time.monotonic()
    async for message in query(prompt=PROMPT, options=options):
        elapsed = time.monotonic() - started
        print(f"[{elapsed:5.1f}s] {type(message).__name__}: {str(message)[:400]}")


if __name__ == "__main__":
    asyncio.run(main())
