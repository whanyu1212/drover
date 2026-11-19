"""Replay a fixed-watchlist fixture offline and print the core's observed outputs."""

import argparse
import asyncio
from pathlib import Path

from pydantic import ValidationError

from drover.research.replay import ReplayError, ReplaySession, run_replay


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path, help="versioned replay fixture in JSON")
    args = parser.parse_args()
    try:
        session = ReplaySession.model_validate_json(args.fixture.read_bytes())
        result = asyncio.run(run_replay(session))
    except ValidationError as err:
        issues: list[str] = []
        for issue in err.errors(include_input=False, include_url=False):
            location = ".".join(str(part) for part in issue["loc"]) or "fixture"
            issues.append(f"{location}: {issue['msg']}")
        parser.exit(1, f"{args.fixture}: {'; '.join(issues)}\n")
    except (OSError, ReplayError) as err:
        parser.exit(1, f"{args.fixture}: {err}\n")
    print(result.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
