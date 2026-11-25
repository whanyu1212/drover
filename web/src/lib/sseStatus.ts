/** Versioned snapshot boundary and reconnecting read-only live stream. */

import type {
  ChartSeries,
  ConsoleLogItem,
  DisciplineMetrics,
  EquityTick,
  ExecutionPlanDiff,
  ExecutionRecord,
  McpCallTrace,
  PlanStance,
  RegimeQuote,
  RiskMode,
  SymbolPlanItem,
} from '../data/terminalData';

export type SseConnectionState = 'mock' | 'connecting' | 'live' | 'fallback';

export interface BuyStatus {
  status: 'clear' | 'partial' | 'blocked' | 'unavailable';
  reason: string;
  blockedSymbols: readonly { symbol: string; reason: string }[];
}

export interface TerminalSnapshot {
  schemaVersion: 1;
  streamId: string;
  sequence: number;
  sessionDate: string;
  generatedAt: string;
  coreInstanceId: string | null;
  health: { status: 'live' | 'stale' | 'unavailable'; reasons: string[]; coreHeartbeatAt: string | null; quoteSyncAt: string | null; accountSyncAt: string | null; marketSession: 'regular' | 'closed' | 'unknown' };
  buyStatus?: BuyStatus;
  orders: readonly { id: string; symbol: string; side: string; quantity: number; status: string; orderType: string; limitPrice: number | null; stopPrice: number | null; filledQuantity: number }[];
  issues: readonly { id: string; severity: 'warning' | 'error' | 'info'; message: string; symbol: string | null; createdAt: string | null }[];
  mode: RiskMode | null;
  clockLabel?: string;
  nlv: number | null;
  nlvRetText: string;
  alphaText?: string;
  dayPnl: number | null;
  dayPnlPct: number | null;
  drawdownText?: string;
  sessionLowText?: string;
  sessionHighText?: string;
  grossExposurePct: number | null;
  deployedUsd: number | null;
  cashUsd: number | null;
  stopsSummary?: string;
  runsSummary?: string;
  lane0Summary?: string;
  lane0Badge?: string;
  lane1Summary?: string;
  lane1Badge?: string;
  lane2Summary?: string;
  lane2Badge?: string;
  riskDefensivePct?: number;
  riskHaltPct?: number;
  discipline?: DisciplineMetrics;
  regime: readonly RegimeQuote[];
  plans: readonly SymbolPlanItem[];
  logs: readonly ConsoleLogItem[];
  executions: readonly ExecutionRecord[];
  series5d: ChartSeries | null;
  series1d: ChartSeries | null;
}

const SNAPSHOT_TIMEOUT_MS = 15_000;

const VALID_STANCES = new Set<PlanStance>(['TARGET', 'KEEP', 'WATCH', 'EXIT']);
const VALID_URGENCIES = new Set(['PASSIVE', 'NORMAL', 'IMMEDIATE']);
const VALID_LOG_TONES = new Set(['emerald', 'cyan', 'amber', 'crimson']);
const VALID_PILL_TONES = new Set(['emerald', 'amber', 'crimson']);
const VALID_EXEC_LANES = new Set(['L0', 'L1', 'L2']);
const VALID_EXEC_KINDS = new Set(['agent_run', 'l0_exit', 'screen', 'risk_transition']);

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
  const reqNum = ['last', 'dayPct', 'currentWeight', 'approvedWeight', 'stop', 'watch', 'tp', 'confidence'];
  return (
    hasStrings(value, reqStr) &&
    isNum(value.qty) && reqNum.every((key) => value[key] === null || isNum(value[key])) &&
    VALID_STANCES.has(value.stance as PlanStance) &&
    VALID_URGENCIES.has(String(value.urgency)) &&
    typeof value.holdOvernight === 'boolean' &&
    (value.avgCost === null || isNum(value.avgCost)) &&
    (value.pl === null || isNum(value.pl)) &&
    isValidBand(value.band) &&
    isNumArray(value.spark) &&
    (value.stopDistancePct === undefined || value.stopDistancePct === null || isNum(value.stopDistancePct))
  );
}

function isValidMcpTrace(value: unknown): value is McpCallTrace {
  return isObject(value) && hasStrings(value, ['tool', 'src']) && isNum(value.ms);
}

function isValidPlanDiff(value: unknown): value is ExecutionPlanDiff {
  if (!isObject(value)) return false;
  return (
    hasStrings(value, ['symbol', 'stance']) &&
    Number.isSafeInteger(value.planId) &&
    (value.prevStance === null || isStr(value.prevStance)) &&
    ['prevWeight', 'requestedWeight', 'approvedWeight', 'prevStop', 'stop', 'tp'].every(
      (key) => value[key] === null || isNum(value[key]),
    ) &&
    Array.isArray(value.adjustments) &&
    value.adjustments.every(isStr)
  );
}

function isValidExecution(value: unknown): value is ExecutionRecord {
  if (!isObject(value)) return false;
  const reqStr = ['id', 'time', 'lane', 'sym', 'pillText', 'n1', 'n2', 'n3', 'n4', 'thesis', 'stats'];
  return (
    hasStrings(value, reqStr) &&
    VALID_EXEC_LANES.has(String(value.lane)) &&
    VALID_PILL_TONES.has(String(value.pillTone)) &&
    (value.kind === undefined || VALID_EXEC_KINDS.has(String(value.kind))) &&
    ['headline', 'invalidation'].every((key) => value[key] === undefined || isStr(value[key])) &&
    (value.model === undefined || value.model === null || isStr(value.model)) &&
    Array.isArray(value.tags) &&
    value.tags.every(isStr) &&
    Array.isArray(value.mcp) &&
    value.mcp.every(isValidMcpTrace) &&
    (value.planDiffs === undefined || checkArray(value.planDiffs, isValidPlanDiff)) &&
    (value.isNoop === undefined || typeof value.isNoop === 'boolean') &&
    (value.slippageBps === undefined || value.slippageBps === null || isNum(value.slippageBps))
  );
}

function isValidDiscipline(value: unknown): value is DisciplineMetrics {
  if (!isObject(value)) return false;
  const countKeys = [
    'stopsCovered',
    'heldCount',
    'guardrailsFired',
    'clampsCount',
    'vetoesCount',
    'zeroChurnKeeps',
    'sessionRuns',
    'pendingTriggers',
  ];
  return (
    hasNumbers(value, countKeys) &&
    (value.avgSlippageBps === null || isNum(value.avgSlippageBps)) &&
    (value.sessionCredits === null || isNum(value.sessionCredits))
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
    isNum(value.eq) &&
    value.eq > 0 &&
    ['spyRet', 'exp'].every((key) => value[key] === null || isNum(value[key])) &&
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
  if (value === null) return true;
  if (!isObject(value) || !isNum(value.yMin) || !isNum(value.yMax) || !isNumArray(value.yLabels)) return false;
  if (!Array.isArray(value.points)) return false;
  return (value.benchmarkAvailable === undefined || typeof value.benchmarkAvailable === 'boolean') && value.yMax >= value.yMin && value.points.every(isValidEquityTick) && isValidXTicks(value.xTicks, value.points.length);
}

function checkArray<T>(value: unknown, guard: (item: unknown) => item is T): boolean {
  return Array.isArray(value) && value.every(guard);
}

function hasValidCoreFields(obj: Record<string, unknown>): boolean {
  const numKeys = ['nlv', 'dayPnl', 'dayPnlPct', 'grossExposurePct', 'deployedUsd', 'cashUsd'];
  return (obj.mode === null || isRiskMode(obj.mode)) && isStr(obj.nlvRetText) && numKeys.every((key) => obj[key] === null || isNum(obj[key]));
}

function isTimestamp(value: unknown): value is string {
  return isStr(value) && /^\d{4}-\d{2}-\d{2}T.*(?:Z|[+-]\d{2}:\d{2})$/.test(value) && Number.isFinite(Date.parse(value));
}

function hasValidMetadata(raw: Record<string, unknown>): boolean {
  return raw.schemaVersion === 1 && isStr(raw.streamId) && raw.streamId.length > 0 &&
    Number.isSafeInteger(raw.sequence) && (raw.sequence as number) >= 0 &&
    isStr(raw.sessionDate) && /^\d{4}-\d{2}-\d{2}$/.test(raw.sessionDate) &&
    Number.isFinite(Date.parse(`${raw.sessionDate}T00:00:00Z`)) && isTimestamp(raw.generatedAt) &&
    (raw.coreInstanceId === null || isStr(raw.coreInstanceId));
}

function isValidHealth(value: unknown): value is TerminalSnapshot['health'] {
  return isObject(value) && ['live', 'stale', 'unavailable'].includes(String(value.status)) &&
    Array.isArray(value.reasons) && value.reasons.every(isStr) &&
    ['regular', 'closed', 'unknown'].includes(String(value.marketSession)) &&
    ['coreHeartbeatAt', 'quoteSyncAt', 'accountSyncAt'].every((key) => value[key] === null || isTimestamp(value[key]));
}

function isValidBuyStatus(value: unknown): value is BuyStatus {
  return isObject(value) && isStr(value.status) &&
    ['clear', 'partial', 'blocked', 'unavailable'].includes(value.status) &&
    isStr(value.reason) && checkArray(
      value.blockedSymbols,
      (item): item is BuyStatus['blockedSymbols'][number] =>
        isObject(item) && hasStrings(item, ['symbol', 'reason']),
    );
}

function isValidOrder(value: unknown): value is TerminalSnapshot['orders'][number] {
  return isObject(value) && hasStrings(value, ['id', 'symbol', 'side', 'status', 'orderType']) &&
    hasNumbers(value, ['quantity', 'filledQuantity']) &&
    ['limitPrice', 'stopPrice'].every((key) => value[key] === null || isNum(value[key]));
}

function isValidIssue(value: unknown): value is TerminalSnapshot['issues'][number] {
  return isObject(value) && hasStrings(value, ['id', 'message']) &&
    ['warning', 'error', 'info'].includes(String(value.severity)) &&
    (value.symbol === null || isStr(value.symbol)) && (value.createdAt === null || isTimestamp(value.createdAt));
}

/** Validate an untrusted SSE JSON payload into a typed TerminalSnapshot. */
export function parseTerminalSnapshot(raw: unknown): TerminalSnapshot | null {
  if (!isObject(raw) || !hasValidCoreFields(raw)) return null;
  if (!hasValidMetadata(raw) || !isValidHealth(raw.health)) return null;
  if (raw.buyStatus !== undefined && !isValidBuyStatus(raw.buyStatus)) return null;
  if (raw.discipline !== undefined && !isValidDiscipline(raw.discipline)) return null;
  if (
    (raw.riskDefensivePct !== undefined && !isNum(raw.riskDefensivePct)) ||
    (raw.riskHaltPct !== undefined && !isNum(raw.riskHaltPct))
  ) {
    return null;
  }
  const optionalStrings = ['clockLabel', 'alphaText', 'drawdownText', 'sessionLowText', 'sessionHighText', 'stopsSummary', 'runsSummary', 'lane0Summary', 'lane0Badge', 'lane1Summary', 'lane1Badge', 'lane2Summary', 'lane2Badge'];
  if (!optionalStrings.every((key) => raw[key] === undefined || isStr(raw[key]))) return null;
  if (!checkArray(raw.orders, isValidOrder) || !checkArray(raw.issues, isValidIssue)) return null;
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

/** Dependencies keep retries and silence detection deterministic in tests. */
export interface StreamRuntime {
  createSource(url: string): Pick<EventSource, 'onopen' | 'onmessage' | 'onerror' | 'close'>;
  now(): number;
  schedule(callback: () => void, delay: number): ReturnType<typeof setTimeout>;
  cancel(timer: ReturnType<typeof setTimeout>): void;
}

export function isCurrentSnapshot(snapshot: TerminalSnapshot, now: number): boolean {
  const age = now - Date.parse(snapshot.generatedAt);
  return age >= -5000 && age <= SNAPSHOT_TIMEOUT_MS;
}

/** Connect with bounded retries; only accepted snapshots refresh the silence deadline. */
export function connectOptionalSse(
  apiUrl: string,
  onStatus: (state: SseConnectionState, detail: string, currentSnapshot: boolean) => void,
  onSnapshot: (snapshot: TerminalSnapshot) => boolean,
  runtime: StreamRuntime = { createSource: (url) => new EventSource(url), now: () => Date.now(), schedule: (callback, delay) => globalThis.setTimeout(callback, delay), cancel: (timer) => globalThis.clearTimeout(timer) },
): () => void {
  const base = apiUrl.trim().replace(/\/$/, '');
  if (!base) {
    onStatus('mock', 'Demo data', false);
    return () => {};
  }
  let stopped = false;
  let accepted = false;
  let attempt = 0;
  let streamId: string | null = null;
  let sequence = -1;
  let source: ReturnType<StreamRuntime['createSource']> | null = null;
  let retry: ReturnType<typeof setTimeout> | undefined;
  let silence: ReturnType<typeof setTimeout> | undefined;
  const connect = () => {
    if (stopped) return;
    onStatus(accepted ? 'fallback' : 'connecting', accepted ? 'Reconnecting · stale data' : 'Demo data · connecting', false);
    const current = runtime.createSource(`${base}/api/stream`);
    source = current;
    const reconnect = () => {
      if (stopped || current !== source) return;
      current.close();
      source = null;
      if (silence !== undefined) runtime.cancel(silence);
      onStatus('fallback', accepted ? 'Disconnected · stale data' : 'Demo data · offline', false);
      retry = runtime.schedule(connect, Math.min(1000 * 2 ** attempt++, 30000));
    };
    const armSilence = (delay = SNAPSHOT_TIMEOUT_MS) => {
      if (silence !== undefined) runtime.cancel(silence);
      silence = runtime.schedule(reconnect, delay);
    };
    armSilence();
    current.onopen = () => {};
    current.onerror = reconnect;
    current.onmessage = (event) => {
      if (stopped || source !== current) return;
      let raw: unknown;
      try { raw = JSON.parse(event.data); } catch { return; }
      const snap = parseTerminalSnapshot(raw);
      if (!snap || (snap.streamId === streamId && snap.sequence <= sequence) || !onSnapshot(snap)) return;
      streamId = snap.streamId;
      sequence = snap.sequence;
      accepted = true;
      attempt = 0;
      const now = runtime.now();
      const currentSnapshot = isCurrentSnapshot(snap, now);
      const remaining = Date.parse(snap.generatedAt) + SNAPSHOT_TIMEOUT_MS - now;
      armSilence(currentSnapshot ? Math.min(SNAPSHOT_TIMEOUT_MS, remaining) : SNAPSHOT_TIMEOUT_MS);
      const live = snap.health.status === 'live' && currentSnapshot;
      const reasons = snap.health.reasons.join(' · ');
      onStatus(live ? 'live' : 'fallback', live ? 'Live data' : `${snap.health.status === 'unavailable' ? 'Unavailable' : 'Stale data'}${reasons ? ` · ${reasons}` : ''}`, currentSnapshot);
    };
  };
  connect();
  return () => {
    stopped = true;
    source?.close();
    if (retry !== undefined) runtime.cancel(retry);
    if (silence !== undefined) runtime.cancel(silence);
  };
}
