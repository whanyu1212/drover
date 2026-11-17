"""Measure read-only Moomoo polling, or summarize an interrupted JSONL run."""

import argparse
import asyncio
import json
import math
from pathlib import Path

from drover.broker.moomoo import MoomooBroker
from drover.broker.moomoo_auth import MoomooTokenProvider
from drover.broker.moomoo_mcp import HostedMcpCaller, PaperAccount
from drover.diagnostics.polling import (
    Measurements,
    Metric,
    ReadOnlyMeasuredCaller,
    run_measurement,
    suppress_probe_logs,
    write_summary,
)


async def measure(account: str, output: Path, seconds: float, symbols: list[str]) -> None:
    output.mkdir(parents=True, exist_ok=True)
    measurements = Measurements(output / "metrics.jsonl")
    measurements.write(Metric(kind="startup_start", at=measurements.clock(), phase="startup"))
    try:
        with measurements.operation("startup_end"):
            caller = ReadOnlyMeasuredCaller(HostedMcpCaller(MoomooTokenProvider()), measurements)
            broker = MoomooBroker(caller, PaperAccount(account))
            # Account discovery is startup overhead, separate from polling distributions.
            async with asyncio.timeout(30):
                await broker.verify_account()
        await run_measurement(broker, measurements, seconds=seconds, watchlist=symbols)
    finally:
        measurements.close()
        write_summary(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--account", help="required for measurement; never persisted")
    parser.add_argument("--seconds", type=float, default=300)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--symbols", default="US.AAPL,US.SPY")
    parser.add_argument("--summarize", action="store_true", help="only summarize existing metrics")
    args = parser.parse_args()
    if args.summarize:
        print(json.dumps(write_summary(args.output), indent=2))
        return
    if not args.account:
        parser.error("--account is required for measurement")
    if not math.isfinite(args.seconds) or args.seconds <= 0:
        parser.error("--seconds must be finite and positive")
    try:
        with suppress_probe_logs():
            asyncio.run(
                measure(
                    args.account,
                    args.output,
                    args.seconds,
                    [s.strip() for s in args.symbols.split(",") if s.strip()],
                )
            )
    except KeyboardInterrupt:
        print("Interrupted; flushed metrics and partial summary retained.")
    except Exception as err:
        # This is the CLI privacy boundary: exception messages can contain secrets.
        print(f"Measurement failed: {type(err).__name__}")
        raise SystemExit(1) from None
    else:
        print(f"Saved {args.output / 'metrics.jsonl'} and {args.output / 'summary.json'}")


if __name__ == "__main__":
    main()
