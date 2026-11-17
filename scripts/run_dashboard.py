"""Serve read-only local telemetry: uv run python scripts/run_dashboard.py."""

import argparse
from pathlib import Path

import uvicorn

from drover.dashboard.app import DashboardConfig, create_app
from drover.risk.config import DEFAULT_RISK_CONFIG, RiskConfig


def main() -> None:
    """Start a loopback-only service; remote access belongs behind an authenticated proxy."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=Path("data/drover.db"))
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--refresh-seconds", type=float, default=2.0)
    parser.add_argument("--origin", action="append", default=None)
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="strategy_config JSON the core runs with; aligns stale thresholds with its gate",
    )
    args = parser.parse_args()
    risk_config = RiskConfig.from_json_file(args.config) if args.config else DEFAULT_RISK_CONFIG
    config = DashboardConfig(
        db_path=args.db,
        refresh_seconds=args.refresh_seconds,
        allowed_origins=tuple(args.origin)
        if args.origin
        else ("http://localhost:4321", "http://127.0.0.1:4321"),
        quote_stale_seconds=risk_config.max_quote_age_s,
        account_stale_seconds=risk_config.max_account_age_s,
    )
    uvicorn.run(create_app(config), host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
