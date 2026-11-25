import assert from 'node:assert/strict';
import { test } from 'node:test';
import { connectOptionalSse, parseTerminalSnapshot } from './sseStatus.ts';

function snapshot(overrides = {}) {
  return { schemaVersion: 1, streamId: 'process-1', sequence: 1, sessionDate: '2026-11-17', generatedAt: '2026-11-17T14:00:00Z', coreInstanceId: null,
    health: { status: 'unavailable', reasons: ['No core heartbeat'], coreHeartbeatAt: null, quoteSyncAt: null, accountSyncAt: null, marketSession: 'unknown' },
    mode: null, nlv: null, nlvRetText: 'Unavailable', dayPnl: null, dayPnlPct: null, grossExposurePct: null, deployedUsd: null, cashUsd: null,
    regime: [], plans: [], logs: [], executions: [], orders: [], issues: [], series5d: null, series1d: null, ...overrides };
}
function harness(accept = () => true) {
  const sources = [], timers = new Map(), statuses = [], received = [];
  let id = 0;
  const runtime = { now: () => Date.parse('2026-11-17T14:00:00Z'),
    createSource: () => { const source = { close() { this.closed = true; } }; sources.push(source); return source; },
    schedule: (fn, delay) => { timers.set(++id, { fn, delay }); return id; }, cancel: (timer) => timers.delete(timer) };
  const stop = connectOptionalSse('http://local', (...status) => statuses.push(status), (value) => { if (!accept(value)) return false; received.push(value); return true; }, runtime);
  const send = (value, source = sources.at(-1)) => source.onmessage({ data: JSON.stringify(value) });
  const fire = (delay) => { const [key, timer] = [...timers].find(([, t]) => t.delay === delay); timers.delete(key); timer.fn(); };
  return { sources, timers, statuses, received, stop, send, fire };
}
test('accepts complete empty session', () => assert.deepEqual(parseTerminalSnapshot(snapshot()), snapshot()));
test('rejects incompatible or incomplete snapshots', () => {
  for (const patch of [{ schemaVersion: 2 }, { plans: undefined }, { series5d: undefined }, { sequence: -1 }, { sequence: 1.2 }, { streamId: '' }, { generatedAt: 'invalid' }, { mode: 'BAD' }, { orders: [{}] }, { issues: [{}] }, { nlv: Infinity }]) assert.equal(parseTerminalSnapshot(snapshot(patch)), null, JSON.stringify(patch));
});
test('stale real data stays accepted', () => {
  const h = harness(); h.send(snapshot()); assert.equal(h.received.length, 1); assert.equal(h.statuses.at(-1)[0], 'fallback'); assert.match(h.statuses.at(-1)[1], /Unavailable/); h.stop();
});
test('orders snapshots within each stream', () => {
  const h = harness(); h.send(snapshot()); h.send(snapshot()); h.send(snapshot({ sequence: 0 })); h.send(snapshot({ streamId: 'new-process', sequence: 0 })); assert.equal(h.received.length, 2); h.stop();
});
test('retries errors and cancels cleanup', () => {
  const h = harness(); h.sources[0].onerror(); assert.equal(h.sources[0].closed, true); h.fire(1000); assert.equal(h.sources.length, 2); h.sources[1].onerror(); h.fire(2000); h.stop(); assert.equal(h.timers.size, 0); assert.equal(h.sources[2].closed, true);
});
test('silence expires open connections', () => {
  const h = harness(); h.send(snapshot({ health: { ...snapshot().health, status: 'live', reasons: [] } })); assert.equal(h.statuses.at(-1)[0], 'live'); h.sources[0].onopen(); h.send({ invalid: true }); h.fire(15000); assert.equal(h.sources[0].closed, true); assert.match(h.statuses.at(-1)[1], /stale/); h.fire(1000); h.send(snapshot({ sequence: 2 })); assert.equal(h.received.length, 2); h.stop();
});
test('old server timestamps cannot be live', () => {
  const h = harness(); h.send(snapshot({ generatedAt: '2026-11-17T13:00:00Z', health: { ...snapshot().health, status: 'live' } })); assert.equal(h.statuses.at(-1)[0], 'fallback'); h.stop();
});
test('accepts nullable quote and plan fields', () => {
  const plan = { sym: 'XYZ', name: 'XYZ', planId: '', stance: 'WATCH', holdOvernight: false, qty: 3, avgCost: null, last: null, dayPct: null, currentWeight: null, approvedWeight: null, stop: null, stopDistancePct: null, band: null, watch: null, tp: null, pl: null, orderRef: '', confidence: null, urgency: 'PASSIVE', spark: [], thesis: '', invalidation: '' };
  assert.ok(parseTerminalSnapshot(snapshot({ plans: [plan] })));
  assert.equal(parseTerminalSnapshot(snapshot({ plans: [{ ...plan, stop: 'bad' }] })), null);
  assert.equal(parseTerminalSnapshot(snapshot({ plans: [{ ...plan, stopDistancePct: 'bad' }] })), null);
});
test('accepts missing benchmark without inventing returns', () => {
  const series = { benchmarkAvailable: false, yMin: 99, yMax: 101, yLabels: [100], xTicks: [{ idx: 0, label: 'now' }], points: [{ t: 'now', eq: 100, spyRet: null, exp: null, fill: null }] };
  assert.ok(parseTerminalSnapshot(snapshot({ series1d: series })));
  assert.equal(parseTerminalSnapshot(snapshot({ series1d: { ...series, benchmarkAvailable: 'false' } })), null);
  assert.equal(parseTerminalSnapshot(snapshot({ series1d: { ...series, xTicks: [{ idx: 1, label: 'out of range' }] } })), null);
});
test('bounds reconnect delays', () => {
  const h = harness();
  for (const delay of [1000, 2000, 4000, 8000, 16000, 30000, 30000]) { h.sources.at(-1).onerror(); h.fire(delay); }
  assert.equal(h.sources.length, 8); h.stop();
});
test('default browser timers keep receiver', (t) => {
  const scheduled = [], cancelled = [];
  const sources = [];
  t.mock.method(globalThis, 'setTimeout', function (callback, delay) {
    assert.equal(this, globalThis, 'browser setTimeout requires the global receiver');
    scheduled.push({ callback, delay });
    return scheduled.length;
  });
  t.mock.method(globalThis, 'clearTimeout', function (timer) {
    assert.equal(this, globalThis, 'browser clearTimeout requires the global receiver');
    cancelled.push(timer);
  });
  const originalSource = Object.getOwnPropertyDescriptor(globalThis, 'EventSource');
  Object.defineProperty(globalThis, 'EventSource', { configurable: true, value: class {
    constructor() { sources.push(this); }
    close() { this.closed = true; }
  } });
  try {
    const stop = connectOptionalSse('http://local', () => {}, () => true);
    assert.equal(scheduled[0].delay, 15000);
    sources[0].onerror();
    assert.equal(scheduled[1].delay, 1000);
    stop();
    assert.deepEqual(cancelled, [1, 2, 1]);
  } finally {
    if (originalSource) Object.defineProperty(globalThis, 'EventSource', originalSource);
    else delete globalThis.EventSource;
  }
});
test('future server timestamps cannot be live', () => {
  const h = harness(); h.send(snapshot({ generatedAt: '2026-11-17T15:00:00Z', health: { ...snapshot().health, status: 'live' } })); assert.equal(h.statuses.at(-1)[0], 'fallback'); h.stop();
});

test('waits for the view to accept', () => {
  let ready = false;
  const h = harness(() => ready);
  const value = snapshot({health:{...snapshot().health,status:'live',reasons:[]}});
  h.send(value); assert.equal(h.received.length,0); assert.notEqual(h.statuses.at(-1)[0],'live');
  ready = true; h.send(value); assert.equal(h.received.length,1); assert.equal(h.statuses.at(-1)[0],'live'); h.stop();
});

test('accepts valid buy status', () => {
  const buyStatus = {
    status: 'partial', reason: 'Some quotes are stale',
    blockedSymbols: [{ symbol: 'US.NVDA', reason: 'Quote expired' }],
  };
  assert.deepEqual(parseTerminalSnapshot(snapshot({ buyStatus }))?.buyStatus, buyStatus);
  assert.equal(parseTerminalSnapshot(snapshot({ buyStatus: { ...buyStatus, status: 'yes' } })), null);
  assert.equal(parseTerminalSnapshot(snapshot({ buyStatus: { ...buyStatus, blockedSymbols: [{}] } })), null);
});

test('distinguishes freshness from health', () => {
  const h = harness();
  h.send(snapshot({ health: { ...snapshot().health, status: 'stale' } }));
  assert.equal(h.statuses.at(-1)[0], 'fallback');
  assert.equal(h.statuses.at(-1)[2], true);
  h.send(snapshot({
    sequence: 2,
    generatedAt: '2026-11-17T13:59:00Z',
    health: { ...snapshot().health, status: 'live' },
  }));
  assert.equal(h.statuses.at(-1)[2], false);
  h.send(snapshot({ sequence: 3, health: { ...snapshot().health, status: 'live' } }));
  assert.equal(h.statuses.at(-1)[2], true);
  h.fire(15000);
  assert.equal(h.statuses.at(-1)[2], false);
  h.stop();
});

test('expires a delayed snapshot on time', () => {
  const h = harness();
  h.send(snapshot({
    generatedAt: '2026-11-17T13:59:46Z',
    health: { ...snapshot().health, status: 'live' },
  }));
  assert.equal(h.statuses.at(-1)[2], true);
  assert.ok([...h.timers.values()].some(({ delay }) => delay === 1000));
  h.fire(1000);
  assert.equal(h.statuses.at(-1)[2], false);
  assert.equal(h.sources[0].closed, true);
  h.stop();
});

test('accepts timestamp tolerance edges', () => {
  for (const generatedAt of ['2026-11-17T13:59:45Z', '2026-11-17T14:00:05Z']) {
    const h = harness();
    h.send(snapshot({ generatedAt, health: { ...snapshot().health, status: 'live' } }));
    assert.equal(h.statuses.at(-1)[2], true, generatedAt);
    h.stop();
  }
});

test('accepts enriched executions and discipline metrics', () => {
  const exec = {
    id: 'l0-plan-12',
    time: 'Nov 17 10:15:00',
    lane: 'L0',
    sym: 'NVDA',
    tags: ['target_exit', 'l0_screen'],
    pillText: 'STOP EXIT',
    pillTone: 'crimson',
    n1: 'Lane 0 virtual stop triggered',
    n2: 'EXIT 0.0% · IMMEDIATE',
    n3: 'AUTO (Lane 0 deterministic)',
    n4: 'SELL 100 filled @ $138.00 · +2.5 bps',
    thesis: 'Stop hit',
    stats: '0 credits · deterministic',
    mcp: [],
    kind: 'l0_exit',
    headline: 'Lane 0 virtual stop triggered · SELL 100',
    invalidation: 'Virtual stop breached',
    isNoop: false,
    model: null,
    slippageBps: 2.5,
    planDiffs: [
      {
        symbol: 'NVDA',
        planId: 12,
        prevStance: 'KEEP',
        stance: 'EXIT',
        prevWeight: 10.0,
        requestedWeight: 0.0,
        approvedWeight: 0.0,
        prevStop: 138.0,
        stop: null,
        tp: null,
        adjustments: [],
      },
    ],
  };
  const discipline = {
    stopsCovered: 3,
    heldCount: 3,
    guardrailsFired: 2,
    clampsCount: 1,
    vetoesCount: 1,
    zeroChurnKeeps: 4,
    avgSlippageBps: 1.5,
    sessionCredits: 0.12,
    sessionRuns: 8,
    pendingTriggers: 0,
  };
  assert.ok(parseTerminalSnapshot(snapshot({ executions: [exec], discipline, riskDefensivePct: -2.0, riskHaltPct: -3.5 })));
  assert.equal(parseTerminalSnapshot(snapshot({ discipline: { ...discipline, stopsCovered: 'bad' } })), null);
  assert.equal(parseTerminalSnapshot(snapshot({ executions: [{ ...exec, planDiffs: [{}] }] })), null);
  assert.equal(parseTerminalSnapshot(snapshot({ executions: [{ ...exec, lane: 'L9' }] })), null);
  assert.equal(parseTerminalSnapshot(snapshot({ executions: [{ ...exec, kind: 'bogus' }] })), null);
  assert.equal(parseTerminalSnapshot(snapshot({ executions: [{ ...exec, headline: { bad: 1 } }] })), null);
  assert.equal(parseTerminalSnapshot(snapshot({ executions: [{ ...exec, model: [] }] })), null);
});
