"""Replay a fixed-watchlist session offline, or export one from a recorded database."""

import argparse
import asyncio
import sys
from datetime import date
from pathlib import Path

from pydantic import ValidationError

from drover.research.export import export_database
from drover.research.replay import ReplayError, ReplaySession, run_replay


def _replay(args: argparse.Namespace) -> None:
    session = ReplaySession.model_validate_json(args.fixture.read_bytes())
    result = asyncio.run(run_replay(session))
    print(result.model_dump_json(indent=2))


def _export(args: argparse.Namespace) -> None:
    session = export_database(args.database, args.session_date)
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
    replay.set_defaults(run=_replay, source="fixture")
    export = commands.add_parser(
        "export", help="write the replay session recorded in a state database"
    )
    export.add_argument("database", type=Path, help="copy of a recorded state database")
    export.add_argument(
        "session_date", type=date.fromisoformat, help="New York session date (YYYY-MM-DD)"
    )
    export.add_argument("-o", "--output", type=Path, help="write the JSON here, not to stdout")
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
