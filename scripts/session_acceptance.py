"""Report operational evidence for one recorded paper session."""

import argparse
import sqlite3
from contextlib import closing
from datetime import date
from pathlib import Path

from drover.core.market_calendar import session_for
from drover.core.store import StateStore
from drover.research.session_acceptance import session_acceptance_report
from drover.risk.config import DEFAULT_RISK_CONFIG, RiskConfig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", required=True, type=Path, help="recorded state database")
    parser.add_argument(
        "--session-date", required=True, type=date.fromisoformat, help="New York date (YYYY-MM-DD)"
    )
    parser.add_argument("--config", type=Path, help="risk configuration used for that session")
    args = parser.parse_args()
    try:
        session = session_for(args.session_date)
        if session is None:
            raise ValueError(f"{args.session_date} is not a trading session")
        if not args.db.is_file():
            raise ValueError(f"{args.db}: no such database")
        config = RiskConfig.from_json_file(args.config) if args.config else DEFAULT_RISK_CONFIG
        with closing(StateStore(args.db.resolve(), read_only=True)) as store:
            report = session_acceptance_report(store, session, config)
    except (OSError, ValueError, sqlite3.Error) as err:
        parser.exit(1, f"{err}\n")
    print(report)


if __name__ == "__main__":
    main()
