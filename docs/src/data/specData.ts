/** Design specification v1.1: implementation status updated through Gate 2 discovery, live dashboard telemetry, and read-only polling diagnostics. Planned requirements are not implementation claims. */

export interface InvariantCard {
  num: string;
  title: string;
  body: string;
}

export interface LaneSpec {
  lane: string;
  runs: string;
  budget: string;
  responsibility: string;
}

export interface TriggerSpec {
  trigger: string;
  lane: string;
  condition: string;
  purpose: string;
}

export interface CadenceStep {
  time: string;
  event: string;
  action: string;
}

export interface McpToolSpec {
  tool: string;
  decision: string;
  shortlist: string;
  backend: string;
}

export interface RiskStateSpec {
  mode: 'NORMAL' | 'DEFENSIVE' | 'HALTED';
  tone: 'up' | 'warn' | 'down';
  trigger: string;
  behaviour: string;
  details: readonly string[];
}

export interface ValidationRule {
  rule: string;
  defaultVal: string;
  enforcement: string;
}

export interface WalkthroughStep {
  time: string;
  title: string;
  summary: string;
}

export interface EmpiricalProbe {
  area: string;
  tools: string;
  finding: string;
}

export interface ModuleStatusRow {
  pkg: string;
  role: string;
  status: string;
  tone: 'up' | 'accent' | 'muted';
}

export const ARCHITECTURAL_INVARIANTS: readonly InvariantCard[] = [
  {
    num: '01',
    title: 'Plans, not raw orders, cross the LLM boundary',
    body: 'Agents emit a structured SymbolPlan (target_weight, urgency, limit_band, stop_price, watch_levels, thesis). Deterministic Python computes share deltas, manages limit orders, and enforces stops continuously.',
  },
  {
    num: '02',
    title: 'Mediated context, zero credential exposure',
    body: 'The agent subprocess mounts only Drover’s in-process MCP server (drover), never mcp.moomoo.com. OAuth tokens never enter agent env, HTML news is stripped in code. Zero-lookahead replay is a planned requirement, not yet implemented.',
  },
  {
    num: '03',
    title: 'Latest-state scheduling, not FIFO queuing',
    body: 'Triggers coalesce inside each symbol’s mailbox. When the worker pulls a dirty symbol, Python constructs a fresh snapshot at pull time—never evaluating stale queued payloads.',
  },
  {
    num: '04',
    title: 'State lives in SQLite, including working memory',
    body: 'Every agent run starts a fresh session, seeded with its own prior SymbolPlan (thesis, invalidation, active levels) from SQLite—preserving multi-hour continuity without conversational drift.',
  },
];

export const THREE_LANES: readonly LaneSpec[] = [
  {
    lane: 'Lane 0 · Fast Reflexes',
    runs: 'Pure Python on every quote (5s) and account poll (15s)',
    budget: '0 LLM credits · probe harness built',
    responsibility: 'Reconciles fills, evaluates NORMAL / DEFENSIVE / HALTED state machine, fires stop_price & take_profit exits, steps limit order convergence.',
  },
  {
    lane: 'Lane 1 · Portfolio Runs',
    runs: 'Qoder SDK (scheduled or risk-escalated)',
    budget: '75s timeout · 12 turns',
    responsibility: 'Implemented: 08:45 & 10:05 ET SCREEN (+ 10:45–15:45 ET bootstrap), 09:35 & 15:45 ET PORTFOLIO_REVIEW, and DEFENSIVE RISK_REVIEW.',
  },
  {
    lane: 'Lane 2 · Symbol Mailbox',
    runs: 'Qoder SDK (coalesced per symbol)',
    budget: '30s timeout · 6 turns',
    responsibility: 'Pops dirty symbols in priority order with a fresh snapshot built at pull time carrying all accumulated triggers.',
  },
];

export const TRIGGER_CATALOGUE: readonly TriggerSpec[] = [
  { trigger: 'STOP_EXIT', lane: 'Lane 0 → Lane 2', condition: 'Quote crosses stop_price or take_profit_price', purpose: 'Lane 0 exits immediately; Lane 2 resets or retires plan' },
  { trigger: 'FILL', lane: 'Lane 2 (high)', condition: 'Incremental fill reconstructed from broker orders', purpose: 'Confirm stop placement and update plan post-entry/trim' },
  { trigger: 'PRICE_BREAK', lane: 'Lane 2 (med)', condition: 'Price crosses watch_level or shortlist trigger', purpose: 'Evaluate breakout, breakdown, or pullback entry' },
  { trigger: 'NEWS', lane: 'Lane 2 (med)', condition: 'Unseen headline on held or watched symbol', purpose: 'Assess catalyst impact before or during a move' },
  { trigger: 'VOL_SPIKE', lane: 'Lane 2 (med)', condition: 'Bar volume/range exceeds k× rolling 20-bar baseline', purpose: 'Catch unscheduled momentum or institutional flow' },
  { trigger: 'BAR_CLOSE', lane: 'Lane 2 (low)', condition: '15m bar closes outside quiet dead-band', purpose: 'Routine check; quiet bars skip wake-up to save credits' },
  { trigger: 'SCREEN', lane: 'Lane 1', condition: '08:45 ET (pre-open), 10:05 ET (post-open), or 10:45–15:45 ET bootstrap', purpose: 'Rank universe after macro prints, opening rotation, or cold/stale mid-session start' },
  { trigger: 'PORTFOLIO_REVIEW', lane: 'Lane 1', condition: '09:35 ET (open) and 15:45 ET (pre-close gate)', purpose: 'Review full book; enforce mandatory overnight hold gate' },
  { trigger: 'RISK_REVIEW', lane: 'Lane 1', condition: 'Portfolio transitions into DEFENSIVE mode', purpose: 'Selectively trim weakest theses before hard halt' },
];

export const SESSION_CADENCE: readonly CadenceStep[] = [
  { time: '08:45 ET', event: 'SCREEN (pre-open)', action: 'Absorb 08:30 macro releases (CPI/NFP/Claims), build 8–12 watchlist, seed initial watch_levels' },
  { time: '09:30 ET', event: 'SESSION_OPEN', action: 'Enable Lane 0 poll-driven virtual stops, order convergence, and intraday trigger detection' },
  { time: '09:35 ET', event: 'PORTFOLIO_REVIEW', action: 'Re-evaluate overnight holdings once opening auction volatility clears' },
  { time: '10:05 ET', event: 'SCREEN (post-open)', action: 'Re-rank on cash-session volume; rotate up to 4 flat picks for opening-range leaders' },
  { time: '09:30–15:45', event: 'Intraday loop', action: 'Lane 0 polls continuously; Lane 2 evaluates coalesced symbol triggers' },
  { time: '15:45 ET', event: 'PORTFOLIO_REVIEW', action: 'Overnight gate: positions lacking hold_overnight=True + valid stop_price flip to EXIT' },
  { time: '16:00 ET', event: 'SESSION_CLOSE', action: 'Implemented: cancel/reconcile working orders, snapshot equity, refresh daily bars. Planned: daily drift & attribution report' },
];

export const PLAN_CONTRACT_SNIPPET = `class PlanUpdate(BaseModel):
    symbol: str
    stance: Literal["TARGET", "KEEP", "EXIT"]
    target_weight: float | None = Field(default=None, ge=0.0, le=1.0)
    urgency: Literal["PASSIVE", "NORMAL", "IMMEDIATE"] = "NORMAL"
    limit_band: tuple[float, float] | None = None
    stop_price: float | None = Field(default=None, gt=0)
    take_profit_price: float | None = Field(default=None, gt=0)
    watch_levels: list[float] = Field(default_factory=list)
    hold_overnight: bool = False
    confidence: float = Field(ge=0.0, le=1.0)
    thesis: str
    invalidation: str
    reason: str`;

export const ROLE_TOOLSETS: readonly McpToolSpec[] = [
  { tool: 'get_market_context(symbols, interval, count)', decision: 'Yes (<=100 bars)', shortlist: 'Yes (<=100 bars)', backend: 'StateStore SQLite cache first, BrokerAdapter fallback' },
  { tool: 'get_order_book(symbol)', decision: 'Yes (top 5 + bps)', shortlist: 'No', backend: 'BrokerAdapter (quote_order_book)' },
  { tool: 'get_news_digest(symbol, limit=5)', decision: 'Yes', shortlist: 'Yes', backend: 'BrokerAdapter (news_search), HTML-stripped, 5-min cache' },
  { tool: 'get_fundamentals_digest(symbol)', decision: 'Yes', shortlist: 'Yes', backend: 'Consensus, target price, P/E and market cap; short-interest/earnings expansion planned' },
  { tool: 'get_macro_calendar()', decision: 'Yes', shortlist: 'Yes', backend: 'Economic calendar adapter; session calendar handled separately' },
  { tool: 'screen_market(filters)', decision: 'No', shortlist: 'Yes (1..50 rows)', backend: 'BrokerAdapter (quote_stock_screen)' },
  { tool: 'get_sector_movers()', decision: 'No', shortlist: 'Yes (top US plates)', backend: 'quote_plate_list + quote_stock_quote + quote_plate_stock' },
  { tool: 'run_backtest(symbol, preset)', decision: 'No', shortlist: 'Yes (3 presets · 0 cr)', backend: 'drover.research preset harness (StateStore + quote_history_kline)' },
  { tool: 'submit_plan(...)', decision: 'Sole output', shortlist: 'No', backend: 'Pydantic PlanUpdate validator → Risk Engine' },
  { tool: 'submit_watchlist(...)', decision: 'No', shortlist: 'Sole output', backend: 'Pydantic WatchlistSubmission → Reconciler & StateStore' },
];

export const RISK_STATES: readonly RiskStateSpec[] = [
  {
    mode: 'NORMAL',
    tone: 'up',
    trigger: 'Initial mode when loss thresholds are not breached; modes only escalate within the NY date',
    behaviour: 'Approves entries and weight adds within dynamic 15% single-name and 100% unlevered gross exposure caps.',
    details: [
      'New TARGET entries & adds allowed inside single-name cap',
      'Mandatory virtual stop_price verified within 5% distance',
      'Asymmetric 1.5% no-trade band suppresses tiny add churn',
    ],
  },
  {
    mode: 'DEFENSIVE',
    tone: 'warn',
    trigger: 'Day P&L ≤ −2.0% or session peak-to-trough Drawdown ≤ −2.5%',
    behaviour: 'Blocks all risk-increasing plans immediately. Wakes Lane 1 RISK_REVIEW once to trim weakest theses while trims & stop tightening proceed.',
    details: [
      'All new entries & weight increases hard-blocked in Python',
      'Trims and EXIT plans bypass no-trade band & 20-min min hold',
      'Trailing stops upward under KEEP continues uninterrupted',
    ],
  },
  {
    mode: 'HALTED',
    tone: 'down',
    trigger: 'Day P&L ≤ −3.5%, kill switch file, or unrecoverable broker 4xx auth loss',
    behaviour: 'Records HALTED, cancels non-halt working orders and attempts marketable-limit flattening during regular hours. Fills are not guaranteed; current rate and attempt caps can delay or prevent completion.',
    details: [
      'Regular-session cancellation and reconciliation of non-halt working orders',
      'Marketable limit flatten on remaining long exposure',
      'Resets on NY date change or explicit owner reset; an active kill switch reasserts HALTED',
    ],
  },
];

export const VALIDATION_RULES: readonly ValidationRule[] = [
  { rule: 'Tradable symbols', defaultVal: 'Active watchlist + holdings', enforcement: 'Off-list PlanUpdate rejected & logged' },
  { rule: 'Long-only cash equity', defaultVal: '0 ≤ w ≤ 15% · gross ≤ 100%', enforcement: 'Oversized weights clamped down proportionally, logged' },
  { rule: 'Mandatory stop on exposure', defaultVal: 'stop_price < ref (≤ 5%)', enforcement: 'Missing/wide stops clamped to max stop distance' },
  { rule: 'Asymmetric no-trade band', defaultVal: '1.5% on risk increases only', enforcement: 'Small adds skipped; reductions bypass this band, not all other gates' },
  { rule: 'Asymmetric min hold', defaultVal: '20 min discretionary flips', enforcement: 'Exempts STOP_EXIT, DEFENSIVE/HALTED, and RISK_REVIEW' },
  { rule: 'Order rate & sanity collar', defaultVal: '5/min · 60/day · ±1.0% last', enforcement: 'Hard pre-trade gate in Executor before broker call' },
];

export const SESSION_WALKTHROUGH: readonly WalkthroughStep[] = [
  {
    time: '08:45 ET',
    title: 'Morning discovery (Lane 1 · SCREEN)',
    summary: 'Quant ranker narrows liquid US stocks to top 25. Shortlist Agent checks macro calendar, news digest, and sector movers, then seeds US.NVDA flat with watch_levels=[142.00, 137.50]. Zero orders sent.',
  },
  {
    time: '10:12 ET',
    title: 'Coalesced trigger burst (Lane 2)',
    summary: 'NVDA crosses $142.00 (PRICE_BREAK), prints 4.1× RVOL (VOL_SPIKE), and catches a supplier headline (NEWS). All three coalesce into 1 fresh snapshot pull; agent calls submit_plan(TARGET 12%, IMMEDIATE, stop=138.80, watch=146.50).',
  },
  {
    time: '10:12:20',
    title: 'Deterministic clamping & convergence (Lane 0)',
    summary: 'Risk Engine validates NORMAL mode, 12% ≤ 15% cap, and 2.4% stop distance. Executor computes 843 shares and places a marketable limit buy at $142.41 with ref="plan-42:1". Reconstructed fill activates $138.80 virtual stop.',
  },
  {
    time: '13:30 ET',
    title: 'Zero-churn stop trailing (stance="KEEP")',
    summary: 'NVDA reaches $146.60. Woken with prior SymbolPlan in prompt, agent emits KEEP with stop_price=143.50, watch_levels=[150.00], hold_overnight=True. SQLite updates stop with zero broker orders.',
  },
  {
    time: '14:20 ET',
    title: 'Fast reversal & DEFENSIVE protection',
    summary: 'If NVDA ticks to $143.40, Lane 0 detects the stop on a subsequent poll and attempts an IMMEDIATE exit without waiting for an LLM; detection, broker and fill latency are separate. If session P&L hits −2.1%, DEFENSIVE blocks new buys and wakes Lane 1 RISK_REVIEW.',
  },
  {
    time: '15:45 ET',
    title: 'Pre-close overnight gate (Lane 1)',
    summary: 'Every holding is reviewed 15 minutes before the bell; any position lacking hold_overnight=True and a valid stop_price flips automatically to EXIT; confirmed flattening before close is an acceptance target, not a guaranteed fill.',
  },
];

export const EMPIRICAL_PROBES: readonly EmpiricalProbe[] = [
  {
    area: 'Paper account',
    tools: 'sim_trade_account_list · sim_trade_cash_info',
    finding: 'Market 100 comes provisioned with $1M cash / $2M buying power. Invalid acc_id returns empty lists silently, making startup MoomooBroker.verify_account() mandatory.',
  },
  {
    area: 'Orders & refs',
    tools: 'sim_trade_input_order · sim_trade_cancel_order',
    finding: 'Supports limit & market orders only (no native broker stops). 100-byte text note stores <plan_id>:<attempt> idempotency refs; symbols normalise cleanly to US.AAPL.',
  },
  {
    area: 'Fills',
    tools: 'sim_trade_history_order_list',
    finding: 'No dedicated fill push endpoint exists. StateStore.apply_orders() reconstructs incremental Fill deltas keyed on (order_id, cum_qty).',
  },
  {
    area: 'Quotes & bars',
    tools: 'quote_stock_quote · quote_cur_kline · quote_history_kline',
    finding: 'Up to 400 quotes/call and 370 bars/call with paging (15m history back to 2020, 1d to 2010). 15m time_key marks bar close time (16:00 ET final regular bar).',
  },
  {
    area: 'News & screening',
    tools: 'quote_stock_screen · quote_market_snapshot · quote_plate_list · news_search',
    finding: 'Server-side screening returns ~1,036 liquid US equities (×1000 integer scaling; 20d turnover reported cumulatively). US plate lists + snapshots enrich sector movers; news_search HTML is stripped in Python.',
  },
  {
    area: 'Sandbox & OAuth',
    tools: 'MoomooTokenProvider · QoderSDKClient',
    finding: 'PKCE refresh tokens renew 2h access tokens headlessly. Agent subprocess runs with tools=[] and zero broker tokens; asyncio.timeout kills leaked qodercli processes cleanly.',
  },
];

export const MODULE_MAP: readonly ModuleStatusRow[] = [
  { pkg: 'drover.core', role: 'StateStore (SQLite WAL), two-tier ingestion, trigger detector, 3-lane scheduler', status: 'implemented · local tests', tone: 'up' },
  { pkg: 'drover.broker', role: 'BrokerAdapter protocol, guarded moomoo MCP client, PKCE OAuth, FakeBroker', status: 'implemented · local tests', tone: 'up' },
  { pkg: 'drover.agent', role: 'Qoder SDK runtime sandbox, mediated drover MCP tools, Decision & Shortlist roles', status: 'decision & shortlist implemented', tone: 'up' },
  { pkg: 'drover.risk', role: 'Graduated NORMAL / DEFENSIVE / HALTED machine, weight clamping, hysteresis', status: 'implemented · local tests', tone: 'up' },
  { pkg: 'drover.execution', role: 'Urgency-aware limit convergence, ref-idempotent retries, Lane 0 virtual stops', status: 'implemented · local tests', tone: 'up' },
  { pkg: 'drover.screener', role: 'Two-pass US universe filter, phase-aware quant ranker, DiscoveryService & rotation reconciler', status: 'implemented · local tests', tone: 'up' },
  { pkg: 'drover.diagnostics', role: 'Sanitized read-only Moomoo polling latency, receipt-gap, and quote-age measurement harness', status: 'implemented · local tests', tone: 'up' },
  { pkg: 'drover.research', role: 'Preset 15m/1d bar backtest harness (implemented); ReplayBroker & attribution planned', status: 'backtest built · replay planned', tone: 'accent' },
  { pkg: 'drover.dashboard', role: 'Read-only FastAPI SSE backend, freshness/readiness probes, and chart-first Quant Terminal; replay planned', status: 'implemented · replay planned', tone: 'accent' },
];
