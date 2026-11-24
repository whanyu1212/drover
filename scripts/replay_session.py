"""Replay a recorded session offline, or export one from a recorded database.

A session after the database's first one starts from the backup taken before its startup:
pass it as `--initial-db` to both `export` and `replay`. Pass the session's config JSON to
`export` as `--config` to replay the session's risk limits rather than the defaults, and
`--until HH:MM` to end the exported window at that New York time.
"""

import argparse
import asyncio
import sys
from datetime import date, time
from pathlib import Path

from pydantic import ValidationError

from drover.core.triggers import TriggerConfig
from drover.research.export import export_database
from drover.research.replay import ReplayError, ReplaySession, run_replay
from drover.risk.config import RiskConfig


def _replay(args: argparse.Namespace) -> None:
    session = ReplaySession.model_validate_json(args.fixture.read_bytes())
    result = asyncio.run(run_replay(session, initial_state=args.initial_db))
    print(result.model_dump_json(indent=2))


def _export(args: argparse.Namespace) -> None:
    config = None if args.config is None else RiskConfig.from_json_file(args.config)
    trigger_config = (
        None if args.trigger_config is None else TriggerConfig.from_json_file(args.trigger_config)
    )
    session = export_database(
        args.database,
        args.session_date,
        initial_state=args.initial_db,
        risk_config=config,
        trigger_config=trigger_config,
        until=args.until,
    )
    output = f"{session.model_dump_json(indent=2, exclude_defaults=True)}\n"
    if args.output is None:
        sys.stdout.write(output)
    else:
        args.output.write_text(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    replay = commands.add_parser(
        "replay", help="replay a session and print the core's observed outputs"
    )
    replay.add_argument("fixture", type=Path, help="versioned replay session in JSON")
    replay.add_argument(
        "--initial-db", type=Path, help="pre-session database the fixture starts from"
    )
    replay.set_defaults(run=_replay, source="fixture")
    export = commands.add_parser(
        "export", help="write the replay session recorded in a state database"
    )
    export.add_argument("database", type=Path, help="copy of a recorded state database")
    export.add_argument(
        "session_date", type=date.fromisoformat, help="New York session date (YYYY-MM-DD)"
    )
    export.add_argument("-o", "--output", type=Path, help="write the JSON here, not to stdout")
    export.add_argument(
        "--initial-db",
        type=Path,
        help="backup of the database taken before the session's startup",
    )
    export.add_argument("--config", type=Path, help="the session's risk config JSON")
    export.add_argument("--trigger-config", type=Path, help="the session's trigger config JSON")
    export.add_argument(
        "--until",
        type=time.fromisoformat,
        help="end the window at this New York time (HH:MM), dropping later frames and output",
    )
    export.set_defaults(run=_export, source="database")
    args = parser.parse_args()
    source: Path = getattr(args, args.source)
    try:
        args.run(args)
    except ValidationError as err:
        issues: list[str] = []
        for issue in err.errors(include_input=False, include_url=False):
            location = ".".join(str(part) for part in issue["loc"]) or "session"
            issues.append(f"{location}: {issue['msg']}")
        parser.exit(1, f"{source}: {'; '.join(issues)}\n")
    except (OSError, ReplayError) as err:
        parser.exit(1, f"{source}: {err}\n")


if __name__ == "__main__":
    main()
