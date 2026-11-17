/** Optional SSE bridge with strict snapshot validation and mock/replay fallback. */

import type {
  ChartSeries,
  ConsoleLogItem,
  EquityTick,
  ExecutionRecord,
  McpCallTrace,
  PlanStance,
  RegimeQuote,
  RiskMode,
  SymbolPlanItem,
} from '../data/terminalData';

export type SseConnectionState = 'mock' | 'connecting' | 'live' | 'fallback';

export interface TerminalSnapshot {
  mode: RiskMode;
  clockLabel?: string;
  nlv: number;
  nlvRetText: string;
  alphaText?: string;
  dayPnl: number;
  dayPnlPct: number;
  drawdownText?: string;
  sessionLowText?: string;
  sessionHighText?: string;
  grossExposurePct: number;
  deployedUsd: number;
  cashUsd: number;
  stopsSummary?: string;
  runsSummary?: string;
  lane0Summary?: string;
  lane0Badge?: string;
  lane1Summary?: string;
  lane1Badge?: string;
  lane2Summary?: string;
  lane2Badge?: string;
  regime?: readonly RegimeQuote[];
  plans?: readonly SymbolPlanItem[];
  logs?: readonly ConsoleLogItem[];
  executions?: readonly ExecutionRecord[];
  series5d?: ChartSeries;
  series1d?: ChartSeries;
}

const VALID_STANCES = new Set<PlanStance>(['TARGET', 'KEEP', 'WATCH', 'EXIT']);
const VALID_URGENCIES = new Set(['PASSIVE', 'NORMAL', 'IMMEDIATE']);
const VALID_LOG_TONES = new Set(['emerald', 'cyan', 'amber', 'crimson']);
const VALID_PILL_TONES = new Set(['emerald', 'amber', 'crimson']);

function isObject(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function isStr(value: unknown): value is string {
  return typeof value === 'string';
}

function isNum(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value);
}

function hasStrings(obj: Record<string, unknown>, keys: readonly string[]): boolean {
  return keys.every((k) => isStr(obj[k]));
}

function hasNumbers(obj: Record<string, unknown>, keys: readonly string[]): boolean {
  return keys.every((k) => isNum(obj[k]));
}

function isNumArray(value: unknown): value is number[] {
  return Array.isArray(value) && value.every(isNum);
}

function isRiskMode(value: unknown): value is RiskMode {
  return value === 'NORMAL' || value === 'DEFENSIVE' || value === 'HALTED';
}

function isValidBand(value: unknown): boolean {
  if (value === null) return true;
  return Array.isArray(value) && value.length === 2 && isNum(value[0]) && isNum(value[1]);
}

function isValidPlan(value: unknown): value is SymbolPlanItem {
  if (!isObject(value)) return false;
  const reqStr = ['sym', 'name', 'planId', 'orderRef', 'thesis', 'invalidation'];
  const reqNum = ['qty', 'last', 'dayPct', 'currentWeight', 'approvedWeight', 'stop', 'watch', 'tp', 'confidence'];
  return (
    hasStrings(value, reqStr) &&
    hasNumbers(value, reqNum) &&
    VALID_STANCES.has(value.stance as PlanStance) &&
    VALID_URGENCIES.has(String(value.urgency)) &&
    typeof value.holdOvernight === 'boolean' &&
    (value.avgCost === null || isNum(value.avgCost)) &&
    (value.pl === null || isNum(value.pl)) &&
    isValidBand(value.band) &&
    isNumArray(value.spark)
  );
}

function isValidMcpTrace(value: unknown): value is McpCallTrace {
  return isObject(value) && hasStrings(value, ['tool', 'src']) && isNum(value.ms);
}

function isValidExecution(value: unknown): value is ExecutionRecord {
  if (!isObject(value)) return false;
  const reqStr = ['id', 'time', 'lane', 'sym', 'pillText', 'n1', 'n2', 'n3', 'n4', 'thesis', 'stats'];
  return (
    hasStrings(value, reqStr) &&
    VALID_PILL_TONES.has(String(value.pillTone)) &&
    Array.isArray(value.tags) &&
    value.tags.every(isStr) &&
    Array.isArray(value.mcp) &&
    value.mcp.every(isValidMcpTrace)
  );
}

function isValidRegime(value: unknown): value is RegimeQuote {
  return (
    isObject(value) &&
    hasStrings(value, ['sym', 'price', 'pct', 'vwap']) &&
    typeof value.up === 'boolean' &&
    isNumArray(value.pts)
  );
}

function isValidLog(value: unknown): value is ConsoleLogItem {
  return (
    isObject(value) &&
    hasStrings(value, ['ts', 'tag', 'msg']) &&
    VALID_LOG_TONES.has(String(value.tone))
  );
}

function isValidFill(value: unknown): boolean {
  if (value === null || value === undefined) return true;
  if (!isObject(value)) return false;
  return (value.kind === 'up' || value.kind === 'down') && isStr(value.label);
}

function isValidEquityTick(value: unknown): value is EquityTick {
  return (
    isObject(value) &&
    isStr(value.t) &&
    hasNumbers(value, ['eq', 'spyRet', 'exp']) &&
    value.eq > 0 &&
    isValidFill(value.fill)
  );
}

function isValidXTicks(value: unknown, pointCount: number): boolean {
  if (!Array.isArray(value)) return false;
  return value.every(
    (tk) => isObject(tk) && Number.isInteger(tk.idx) && (tk.idx as number) >= 0 && (tk.idx as number) < pointCount && isStr(tk.label),
  );
}

function hasValidChartSeries(value: unknown): boolean {
  if (value === undefined) return true;
  if (!isObject(value) || !hasNumbers(value, ['yMin', 'yMax']) || !isNumArray(value.yLabels)) return false;
  if (!Array.isArray(value.points) || value.points.length === 0) return false;
  return value.points.every(isValidEquityTick) && isValidXTicks(value.xTicks, value.points.length);
}

function checkArray<T>(value: unknown, guard: (item: unknown) => item is T): boolean {
  return value === undefined || (Array.isArray(value) && value.every(guard));
}

function hasValidCoreFields(obj: Record<string, unknown>): boolean {
  const numKeys = ['nlv', 'dayPnl', 'dayPnlPct', 'grossExposurePct', 'deployedUsd', 'cashUsd'];
  return isRiskMode(obj.mode) && isStr(obj.nlvRetText) && hasNumbers(obj, numKeys);
}

/** Validate an untrusted SSE JSON payload into a typed TerminalSnapshot. */
export function parseTerminalSnapshot(raw: unknown): TerminalSnapshot | null {
  if (!isObject(raw) || !hasValidCoreFields(raw)) return null;
  if (
    !checkArray(raw.plans, isValidPlan) ||
    !checkArray(raw.executions, isValidExecution) ||
    !checkArray(raw.regime, isValidRegime) ||
    !checkArray(raw.logs, isValidLog)
  ) {
    return null;
  }
  if (!hasValidChartSeries(raw.series5d) || !hasValidChartSeries(raw.series1d)) return null;
  return raw as unknown as TerminalSnapshot;
}

/**
 * Connect to FastAPI read-only `/api/stream` if `apiUrl` is configured.
 * Transitions to `live` only after a valid snapshot is accepted by `onSnapshot`,
 * and preserves live status styling across heartbeats once live data is mounted.
 */
export function connectOptionalSse(
  apiUrl: string,
  onStatus: (state: SseConnectionState, detail: string) => void,
  onSnapshot: (snapshot: TerminalSnapshot) => boolean,
): () => void {
  const base = apiUrl.trim().replace(/\/$/, '');
  if (!base || typeof EventSource === 'undefined') {
    onStatus('mock', 'MOCK DATA · REPLAY READY');
    return () => {};
  }

  let hasAcceptedLive = false;
  onStatus('connecting', 'MOCK DATA · AWAITING SNAPSHOT');
  const source = new EventSource(`${base}/api/stream`);

  source.onopen = () => {
    if (!hasAcceptedLive) onStatus('connecting', 'MOCK DATA · AWAITING SNAPSHOT');
  };

  source.onmessage = (event) => {
    let parsed: unknown;
    try {
      parsed = JSON.parse(event.data);
    } catch {
      return;
    }
    const snapshot = parseTerminalSnapshot(parsed);
    if (snapshot && onSnapshot(snapshot)) {
      hasAcceptedLive = true;
      onStatus('live', 'LIVE SSE · FASTAPI');
    } else if (!hasAcceptedLive) {
      onStatus('connecting', 'MOCK DATA · AWAITING SNAPSHOT');
    }
  };

  source.onerror = () => {
    source.close();
    if (hasAcceptedLive) {
      onStatus('fallback', 'LIVE STREAM DISCONNECTED · STALE');
    } else {
      onStatus('fallback', 'MOCK DATA · OFFLINE FALLBACK');
    }
  };

  return () => {
    source.close();
  };
}
