/** Typed v1.0 mock telemetry and fixtures for the Drover Live dashboard. */

export type RiskMode = 'NORMAL' | 'DEFENSIVE' | 'HALTED';
export type SurfaceMode = 'obsidian' | 'polar';
export type PlanStance = 'TARGET' | 'KEEP' | 'WATCH' | 'EXIT';

export interface RegimeQuote {
  sym: string;
  price: string;
  pct: string;
  vwap: string;
  up: boolean;
  pts: readonly number[];
}

export interface EquityTick {
  t: string;
  eq: number;
  spyRet: number | null;
  exp: number | null;
  fill: { kind: 'up' | 'down'; label: string } | null;
}

export interface ChartSeries {
  benchmarkAvailable?: boolean;
  yMin: number;
  yMax: number;
  yLabels: readonly number[];
  points: readonly EquityTick[];
  xTicks: readonly { idx: number; label: string }[];
}

export interface SymbolPlanItem {
  sym: string;
  name: string;
  planId: string;
  stance: PlanStance;
  holdOvernight: boolean;
  qty: number;
  avgCost: number | null;
  last: number | null;
  dayPct: number | null;
  currentWeight: number | null;
  approvedWeight: number | null;
  stop: number | null;
  stopDistancePct?: number | null;
  band: readonly [number, number] | null;
  watch: number | null;
  tp: number | null;
  pl: number | null;
  orderRef: string;
  confidence: number | null;
  urgency: 'PASSIVE' | 'NORMAL' | 'IMMEDIATE';
  spark: readonly number[];
  thesis: string;
  invalidation: string;
  flash?: '' | 'emerald' | 'amber';
}

export interface ConsoleLogItem {
  ts: string;
  tag: 'L0' | 'L1' | 'L2' | 'EXEC' | 'RISK';
  tone: 'emerald' | 'cyan' | 'amber' | 'crimson';
  msg: string;
}

export interface McpCallTrace {
  tool: string;
  src: string;
  ms: number;
}

export interface ExecutionPlanDiff {
  symbol: string;
  planId: number;
  prevStance: string | null;
  stance: string;
  prevWeight: number | null;
  requestedWeight: number | null;
  approvedWeight: number | null;
  prevStop: number | null;
  stop: number | null;
  tp: number | null;
  adjustments: readonly string[];
}

export interface DisciplineMetrics {
  stopsCovered: number;
  heldCount: number;
  guardrailsFired: number;
  clampsCount: number;
  vetoesCount: number;
  zeroChurnKeeps: number;
  avgSlippageBps: number | null;
  sessionCredits: number | null;
  sessionRuns: number;
  pendingTriggers: number;
}

export type ExecutionTag = 'target_exit' | 'keep' | 'clamped_blocked' | 'l0_screen' | 'noop';

export interface ExecutionRecord {
  id: string;
  time: string;
  lane: 'L0' | 'L1' | 'L2';
  sym: string;
  tags: readonly ExecutionTag[];
  pillText: string;
  pillTone: 'emerald' | 'amber' | 'crimson';
  n1: string;
  n2: string;
  n3: string;
  n4: string;
  thesis: string;
  stats: string;
  mcp: readonly McpCallTrace[];
  kind?: 'agent_run' | 'l0_exit' | 'screen' | 'risk_transition';
  headline?: string;
  invalidation?: string;
  isNoop?: boolean;
  model?: string | null;
  slippageBps?: number | null;
  planDiffs?: readonly ExecutionPlanDiff[];
}

export const REGIME_QUOTES: readonly RegimeQuote[] = [
  { sym: 'SPY', price: '592.40', pct: '+0.48%', vwap: '▲vwap', up: true, pts: [589.8, 590.4, 590.1, 591.2, 591.9, 592.4] },
  { sym: 'QQQ', price: '514.10', pct: '+0.82%', vwap: '▲vwap', up: true, pts: [510.1, 510.9, 511.8, 512.4, 513.3, 514.1] },
  { sym: 'IWM', price: '236.80', pct: '−0.15%', vwap: '▼vwap', up: false, pts: [237.4, 237.2, 237.5, 237.0, 236.7, 236.8] },
  { sym: 'TLT', price: '90.42', pct: '−0.31%', vwap: '', up: false, pts: [90.75, 90.68, 90.62, 90.51, 90.46, 90.42] },
  { sym: 'SOXX', price: '228.90', pct: '+1.84%', vwap: '▲vwap', up: true, pts: [224.8, 225.7, 226.3, 227.1, 228.2, 228.9] },
];

export const CHART_SERIES: Record<'5D' | '1D', ChartSeries> = {
  '5D': {
    yMin: 996000,
    yMax: 1030000,
    yLabels: [1030000, 1020000, 1010000, 1000000],
    points: [
      { t: 'Mon 09:30', eq: 1000000, spyRet: 0.0, exp: 0, fill: null },
      { t: 'Mon 13:00', eq: 1004200, spyRet: 0.32, exp: 22.0, fill: { kind: 'up', label: 'BUY AAPL' } },
      { t: 'Mon 16:00', eq: 1006850, spyRet: 0.45, exp: 22.4, fill: null },
      { t: 'Tue 10:30', eq: 1009900, spyRet: 0.78, exp: 31.2, fill: { kind: 'up', label: 'BUY MSFT' } },
      { t: 'Tue 15:45', eq: 1007400, spyRet: 0.55, exp: 30.8, fill: null },
      { t: 'Wed 11:15', eq: 1012800, spyRet: 0.94, exp: 42.5, fill: { kind: 'up', label: 'BUY NVDA' } },
      { t: 'Wed 15:45', eq: 1016400, spyRet: 1.15, exp: 42.8, fill: null },
      { t: 'Thu 10:05', eq: 1014200, spyRet: 1.02, exp: 28.4, fill: { kind: 'down', label: 'TRIM AAPL' } },
      { t: 'Thu 16:00', eq: 1018190, spyRet: 1.33, exp: 28.7, fill: null },
      { t: 'Fri 09:45', eq: 1020450, spyRet: 1.52, exp: 37.2, fill: { kind: 'up', label: 'BUY AMZN' } },
      { t: 'Fri 12:15', eq: 1022900, spyRet: 1.68, exp: 37.4, fill: null },
      { t: 'Fri 14:35', eq: 1024310, spyRet: 1.81, exp: 37.5, fill: null },
    ],
    xTicks: [
      { idx: 0, label: 'MON 10' },
      { idx: 3, label: 'TUE 11' },
      { idx: 5, label: 'WED 12' },
      { idx: 7, label: 'THU 13' },
      { idx: 11, label: 'FRI 14:35' },
    ],
  },
  '1D': {
    yMin: 1016000,
    yMax: 1027000,
    yLabels: [1026000, 1023000, 1020000, 1017000],
    points: [
      { t: '09:30 ET', eq: 1018190, spyRet: 0.0, exp: 28.7, fill: null },
      { t: '09:40 ET', eq: 1019600, spyRet: 0.14, exp: 26.2, fill: { kind: 'down', label: 'TRIM AAPL 120' } },
      { t: '10:12 ET', eq: 1020950, spyRet: 0.28, exp: 35.4, fill: { kind: 'up', label: 'BUY NVDA' } },
      { t: '11:00 ET', eq: 1022150, spyRet: 0.34, exp: 35.6, fill: null },
      { t: '11:47 ET', eq: 1021200, spyRet: 0.21, exp: 35.5, fill: null },
      { t: '12:30 ET', eq: 1022600, spyRet: 0.31, exp: 35.6, fill: null },
      { t: '13:05 ET', eq: 1023480, spyRet: 0.39, exp: 35.7, fill: null },
      { t: '14:00 ET', eq: 1023950, spyRet: 0.44, exp: 35.7, fill: null },
      { t: '14:32 ET', eq: 1024310, spyRet: 0.48, exp: 37.5, fill: { kind: 'up', label: 'AMZN CONVERGE' } },
    ],
    xTicks: [
      { idx: 0, label: '09:30' },
      { idx: 2, label: '10:12' },
      { idx: 4, label: '11:47' },
      { idx: 6, label: '13:05' },
      { idx: 8, label: '14:35 ET' },
    ],
  },
};

export const INITIAL_PLANS: readonly SymbolPlanItem[] = [
  {
    sym: 'NVDA',
    name: 'NVIDIA Corp.',
    planId: 'plan-41',
    stance: 'KEEP',
    holdOvernight: true,
    qty: 680,
    avgCost: 136.5,
    last: 141.2,
    dayPct: 1.95,
    currentWeight: 9.4,
    approvedWeight: 9.4,
    stop: 136.2,
    band: [139.8, 141.6],
    watch: 142.0,
    tp: 146.5,
    pl: 3196,
    orderRef: 'none (0 churn)',
    confidence: 0.84,
    urgency: 'NORMAL',
    spark: [138.6, 139.0, 139.4, 139.1, 139.9, 140.4, 140.2, 140.9, 141.2],
    thesis:
      'Data-center GPU supply commentary and SOXX relative strength (+1.84%) hold above 15m VWAP; watching $142.00 pivot for high-volume breakout.',
    invalidation: '15m close below $136.20 opening-range support or SOXX losing VWAP.',
  },
  {
    sym: 'AAPL',
    name: 'Apple Inc.',
    planId: 'plan-38',
    stance: 'KEEP',
    holdOvernight: true,
    qty: 440,
    avgCost: 224.1,
    last: 229.8,
    dayPct: 1.18,
    currentWeight: 9.9,
    approvedWeight: 9.9,
    stop: 225.4,
    band: null,
    watch: 232.0,
    tp: 235.0,
    pl: 2508,
    orderRef: 'plan-38:1 (filled)',
    confidence: 0.78,
    urgency: 'PASSIVE',
    spark: [227.1, 227.6, 228.0, 228.5, 228.3, 229.0, 229.3, 229.5, 229.8],
    thesis:
      'Trimmed 120 shares at 09:40 ET into morning gap strength; riding core 440 shares with Lane 0 virtual stop locked above entry.',
    invalidation: 'Break below $225.40 intraday higher-low or sharp XLK reversal.',
  },
  {
    sym: 'MSFT',
    name: 'Microsoft Corp.',
    planId: 'plan-39',
    stance: 'KEEP',
    holdOvernight: false,
    qty: 230,
    avgCost: 428.6,
    last: 421.9,
    dayPct: -1.56,
    currentWeight: 9.5,
    approvedWeight: 9.5,
    stop: 418.2,
    band: null,
    watch: 426.0,
    tp: 434.0,
    pl: -1541,
    orderRef: 'EXIT vetoed (min-hold)',
    confidence: 0.56,
    urgency: 'NORMAL',
    spark: [428.2, 427.1, 425.8, 424.0, 423.1, 422.4, 421.5, 422.1, 421.9],
    thesis:
      'Pullback testing VWAP shelf; discretionary panic exit at 11:47 rejected by 20-minute min-hold gate while Lane 0 stop $418.20 protects tail.',
    invalidation: 'Tick at or below $418.20 triggers immediate Lane 0 STOP_EXIT.',
  },
  {
    sym: 'AMZN',
    name: 'Amazon.com Inc.',
    planId: 'plan-44',
    stance: 'TARGET',
    holdOvernight: false,
    qty: 420,
    avgCost: 212.8,
    last: 214.5,
    dayPct: 1.82,
    currentWeight: 8.8,
    approvedWeight: 10.5,
    stop: 210.4,
    band: [213.9, 215.1],
    watch: 217.5,
    tp: 221.0,
    pl: 714,
    orderRef: 'plan-44:1 · BUY 80 @ 214.45',
    confidence: 0.86,
    urgency: 'NORMAL',
    spark: [210.6, 211.2, 211.8, 212.9, 213.4, 213.8, 214.2, 214.4, 214.5],
    thesis:
      '15m range breakout (+1.8% in 5m on 2.4x RVOL); converging from 8.8% toward 10.5% approved weight inside $213.90–$215.10 band.',
    invalidation: 'Loss of $210.40 breakout shelf.',
  },
  {
    sym: 'AVGO',
    name: 'Broadcom Inc.',
    planId: 'plan-31',
    stance: 'WATCH',
    holdOvernight: false,
    qty: 0,
    avgCost: null,
    last: 179.4,
    dayPct: 0.92,
    currentWeight: 0.0,
    approvedWeight: 0.0,
    stop: 175.0,
    band: [181.8, 183.1],
    watch: 182.0,
    tp: 188.5,
    pl: null,
    orderRef: 'Armed @ $182.00',
    confidence: 0.72,
    urgency: 'NORMAL',
    spark: [177.8, 178.1, 178.5, 178.2, 178.9, 179.1, 179.0, 179.3, 179.4],
    thesis:
      'High-RS semiconductor peer from 10:05 ET Shortlist rotation; waiting flat for $182.00 multi-day pivot breakout.',
    invalidation: 'Rejection at $182.00 or drop below $175.00 prior-day low.',
  },
  {
    sym: 'META',
    name: 'Meta Platforms',
    planId: 'plan-24',
    stance: 'WATCH',
    holdOvernight: false,
    qty: 0,
    avgCost: null,
    last: 584.2,
    dayPct: -0.28,
    currentWeight: 0.0,
    approvedWeight: 0.0,
    stop: 576.0,
    band: [589.5, 592.2],
    watch: 590.0,
    tp: 604.0,
    pl: null,
    orderRef: 'Armed @ $590.00',
    confidence: 0.65,
    urgency: 'PASSIVE',
    spark: [586.5, 586.0, 585.4, 584.9, 585.2, 584.7, 584.4, 584.0, 584.2],
    thesis: 'Consolidating below $590.00 resistance; zero capital deployed until upside PRICE_BREAK trigger fires.',
    invalidation: 'Close below $576.00 20-day VWAP anchor.',
  },
];

export const INITIAL_CONSOLE_LOGS: readonly ConsoleLogItem[] = [
  { ts: '14:32:07', tag: 'EXEC', tone: 'amber', msg: 'AMZN plan-44:1 BUY 80 @ 214.45 working' },
  { ts: '14:32:04', tag: 'L2', tone: 'cyan', msg: 'AMZN PRICE_BREAK +1.8% -> TARGET 10.5%' },
  { ts: '13:05:19', tag: 'L2', tone: 'emerald', msg: 'NVDA VOL_SPIKE 3.1x -> KEEP stop 136.20' },
  { ts: '11:47:42', tag: 'RISK', tone: 'crimson', msg: 'MSFT EXIT vetoed (12m < 20m min-hold)' },
  { ts: '10:05:00', tag: 'L1', tone: 'cyan', msg: 'SCREEN rotated 2 flat slots -> armed AVGO' },
  { ts: '09:40:04', tag: 'L0', tone: 'emerald', msg: 'AAPL plan-38:1 SELL 120 filled @ 229.10' },
];

export const INITIAL_EXECUTIONS: readonly ExecutionRecord[] = [
  {
    id: 'qt-44',
    time: '14:32:07 ET',
    lane: 'L2',
    sym: 'AMZN',
    tags: ['target_exit'],
    pillText: 'CONVERGING · plan-44:1',
    pillTone: 'amber',
    kind: 'agent_run',
    headline: 'BUY 80 LMT @ $214.45 · converging 8.8% → 10.5%',
    invalidation: 'Loss of $210.40 breakout shelf.',
    model: 'qoder-pro',
    slippageBps: 1.4,
    n1: 'PRICE_BREAK (+1.8% / 5m) + 2.4× RVOL',
    n2: 'TARGET 10.5% · NORMAL · [213.90, 215.10]',
    n3: 'PASS (10.5% ≤ 15% cap · +1.7% ≥ 1.5% band)',
    n4: 'BUY 80 LMT @ 214.45 · ref plan-44:1',
    thesis:
      'Breakout above opening range confirmed by institutional RVOL and QQQ strength; adding final 1.7% inside tight collar.',
    stats: '2 turns · 3.2s · 0.04 cr',
    planDiffs: [
      {
        symbol: 'AMZN',
        planId: 44,
        prevStance: 'KEEP',
        stance: 'TARGET',
        prevWeight: 8.8,
        requestedWeight: 10.5,
        approvedWeight: 10.5,
        prevStop: 208.5,
        stop: 210.4,
        tp: 221.0,
        adjustments: [],
      },
    ],
    mcp: [
      { tool: 'get_market_context("AMZN,QQQ", "15m", 24)', src: 'SQLite Cache', ms: 3 },
      { tool: 'get_order_book("AMZN")', src: 'Broker MCP (2.3 bps)', ms: 118 },
      { tool: 'submit_plan(AMZN, TARGET 10.5%)', src: 'Pydantic + Risk', ms: 2 },
    ],
  },
  {
    id: 'qt-41',
    time: '13:05:19 ET',
    lane: 'L2',
    sym: 'NVDA',
    tags: ['keep'],
    pillText: 'KEEP · 0 CHURN',
    pillTone: 'emerald',
    kind: 'agent_run',
    headline: '0 orders · stop trailed $135.40 → $136.20',
    invalidation: '15m close below $136.20 opening-range support.',
    model: 'qoder-pro',
    n1: 'VOL_SPIKE (3.1× 20-bar avg)',
    n2: 'KEEP · stop $136.20 · hold_overnight=True',
    n3: 'PASS (0 share delta · stop trailed up)',
    n4: '0 orders · SQLite stop armed @ $136.20',
    thesis:
      'Volume spike was a single dark-pool print inside a balanced book; trailing virtual stop higher without paying spread.',
    stats: '2 turns · 4.1s · 0.04 cr',
    planDiffs: [
      {
        symbol: 'NVDA',
        planId: 41,
        prevStance: 'TARGET',
        stance: 'KEEP',
        prevWeight: 9.4,
        requestedWeight: null,
        approvedWeight: 9.4,
        prevStop: 135.4,
        stop: 136.2,
        tp: 146.5,
        adjustments: [],
      },
    ],
    mcp: [
      { tool: 'get_order_book("NVDA")', src: 'Broker MCP (1.4 bps)', ms: 104 },
      { tool: 'get_news_digest("NVDA", 5)', src: '5m Cache (HTML strip)', ms: 4 },
      { tool: 'submit_plan(NVDA, KEEP)', src: 'Pydantic + Risk', ms: 1 },
    ],
  },
  {
    id: 'qt-40',
    time: '12:30:04 ET',
    lane: 'L2',
    sym: 'AAPL',
    tags: ['noop'],
    pillText: 'NO-OP',
    pillTone: 'emerald',
    kind: 'agent_run',
    isNoop: true,
    headline: 'Routine BAR_CLOSE check — no plan changes',
    model: 'qoder-pro',
    n1: 'BAR_CLOSE (15m)',
    n2: '0 accepted submissions',
    n3: '0 recorded errors',
    n4: '0 orders · existing stop $225.40 intact',
    thesis: 'Routine check — no plan changes proposed.',
    stats: '1 turn · 1.6s · 0.02 cr',
    mcp: [{ tool: 'get_market_context("AAPL,XLK", "15m", 12)', src: 'SQLite Cache', ms: 2 }],
  },
  {
    id: 'qt-39',
    time: '11:47:42 ET',
    lane: 'L2',
    sym: 'MSFT',
    tags: ['target_exit', 'clamped_blocked'],
    pillText: 'VETOED · MIN-HOLD',
    pillTone: 'crimson',
    kind: 'agent_run',
    headline: 'VETO: 20m min-hold blocked EXIT · L0 stop $418.20 armed',
    invalidation: 'Tick at or below $418.20 triggers immediate Lane 0 STOP_EXIT.',
    model: 'qoder-pro',
    n1: 'PRICE_BREAK (−2.1% / 10m)',
    n2: 'EXIT (0.0%) · IMMEDIATE',
    n3: 'VETO: 20-min asymmetric hold (opened 12m ago)',
    n4: '0 orders · L0 stop $418.20 kept live',
    thesis: 'Sudden 10-minute air pocket on thin news; risk engine blocked discretionary flip while L0 stop remains armed.',
    stats: '1 turn · 2.8s · 0.03 cr',
    mcp: [
      { tool: 'get_news_digest("MSFT", 5)', src: 'Broker MCP (sanitised)', ms: 142 },
      { tool: 'submit_plan(MSFT, EXIT)', src: 'Risk Engine Veto', ms: 2 },
    ],
  },
  {
    id: 'qt-38',
    time: '10:12:18 ET',
    lane: 'L2',
    sym: 'NVDA',
    tags: ['target_exit', 'clamped_blocked'],
    pillText: 'CLAMPED 18% → 15%',
    pillTone: 'amber',
    kind: 'agent_run',
    headline: 'BUY 680 filled @ $136.50 · +1.2 bps (clamped 18% → 15%)',
    invalidation: '15m close below $135.40.',
    model: 'qoder-pro',
    slippageBps: 1.2,
    n1: 'PRICE_BREAK + VOL_SPIKE + NEWS (3 coalesced)',
    n2: 'TARGET 18.0% · IMMEDIATE · stop $135.40',
    n3: 'CLAMPED: 18.0% → 15.0% single-name cap',
    n4: 'BUY 680 filled @ $136.50 · ref plan-38:1',
    thesis:
      'High-conviction semiconductor catalyst aligned with SOXX breakout; risk engine clamped weight cleanly to 15.0%.',
    stats: '3 turns · 6.9s · 0.05 cr',
    planDiffs: [
      {
        symbol: 'NVDA',
        planId: 38,
        prevStance: 'WATCH',
        stance: 'TARGET',
        prevWeight: 0,
        requestedWeight: 18.0,
        approvedWeight: 15.0,
        prevStop: null,
        stop: 135.4,
        tp: 146.5,
        adjustments: ['clamped weight 0.180 -> 0.150 (single-name cap)'],
      },
    ],
    mcp: [
      { tool: 'get_news_digest("NVDA", 5)', src: 'Broker MCP (sanitised)', ms: 130 },
      { tool: 'get_fundamentals_digest("NVDA")', src: 'Daily SQLite Cache', ms: 2 },
      { tool: 'submit_plan(NVDA, TARGET 18%)', src: 'Risk Clamp 15%', ms: 2 },
    ],
  },
  {
    id: 'qt-36',
    time: '10:05:00 ET',
    lane: 'L1',
    sym: 'AVGO, META',
    tags: ['l0_screen'],
    pillText: 'SCREEN · 2 ARMED',
    pillTone: 'emerald',
    kind: 'screen',
    headline: 'POST_OPEN SCREEN (142 scanned) → armed AVGO, META',
    n1: 'POST_OPEN SCREEN (142 scanned)',
    n2: '2 flat watchlist slots rotated',
    n3: 'PASS (liquidity & sector filters)',
    n4: 'AVGO ($182.00 pivot), META ($590.00 pivot)',
    thesis: 'High-RS semiconductor and large-cap tech leaders promoted after opening range formation.',
    stats: '24 ranked · 6.4s',
    mcp: [
      { tool: 'screen_market', src: 'Screener', ms: 112 },
      { tool: 'submit_watchlist', src: 'Shortlist Gate', ms: 2 },
    ],
  },
  {
    id: 'qt-35',
    time: '09:40:04 ET',
    lane: 'L1',
    sym: 'AAPL',
    tags: ['target_exit'],
    pillText: 'FILLED · TRIM',
    pillTone: 'emerald',
    kind: 'agent_run',
    headline: 'SELL 120 filled @ $229.10 · −0.8 bps',
    invalidation: 'Break below $225.40 intraday higher-low.',
    model: 'qoder-pro',
    slippageBps: -0.8,
    n1: 'PORTFOLIO_REVIEW (09:35 post-open)',
    n2: 'TARGET 9.9% (trim from 12.6%)',
    n3: 'PASS (trims exempt from no-trade band)',
    n4: 'SELL 120 filled @ $229.10 · ref plan-35:1',
    thesis: 'Taking partial gains into opening gap resistance while riding core 440 shares above rising 15m VWAP.',
    stats: '4 turns · 8.1s · 0.05 cr',
    planDiffs: [
      {
        symbol: 'AAPL',
        planId: 35,
        prevStance: 'TARGET',
        stance: 'TARGET',
        prevWeight: 12.6,
        requestedWeight: 9.9,
        approvedWeight: 9.9,
        prevStop: 222.0,
        stop: 225.4,
        tp: 235.0,
        adjustments: [],
      },
    ],
    mcp: [
      { tool: 'get_market_context("AAPL,XLK", "15m", 20)', src: 'SQLite Cache', ms: 3 },
      { tool: 'submit_plan(AAPL, TARGET 9.9%)', src: 'Risk Engine Pass', ms: 2 },
    ],
  },
];
