# drover

Event-driven AI paper-trading agent for the Moomoo SG x Qoder AI Trading Agent Challenge.

A deterministic always-on core streams market data, detects events and enforces risk limits.
An LLM agent (Qoder Agent SDK) is woken only when an event fires and returns one structured
decision, which must pass a code-based risk gate before any simulated order is placed.

## Layout

| Package | Spec component |
| --- | --- |
| `drover.core` | Ingestion, state store, event detector, event queue |
| `drover.broker` | Broker adapter over moomoo (OpenD or hosted API) |
| `drover.agent` | Decision agent and daily shortlist on the Qoder Agent SDK |
| `drover.risk` | Risk gate |
| `drover.execution` | Executor and fill reconciliation |
| `drover.screener` | Daily universe and quant screen |
| `drover.research` | Offline backtest harness and promotion check |
| `drover.dashboard` | Read-only FastAPI dashboard with Server-Sent Events |

## Setup

```bash
uv sync
cp .env.example .env   # add your Qoder personal access token
uv run pytest
uv run ruff check . && uv run ruff format --check . && uv run pyright
```
