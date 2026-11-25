import assert from 'node:assert/strict';
import { test } from 'node:test';
import {
  computeExecutionCounts,
  extractSymbols,
  filterExecutions,
  pickDefaultExpandedId,
  renderLedgerHtml,
} from './executionList.ts';

function rec(overrides = {}) {
  return {
    id: 'run-1',
    time: '10:00:00 ET',
    lane: 'L2',
    sym: 'NVDA',
    tags: ['target_exit'],
    pillText: 'FILLED · BUY',
    pillTone: 'emerald',
    n1: 'PRICE_BREAK',
    n2: 'TARGET 10.0%',
    n3: 'PASS',
    n4: 'BUY 10 filled @ $100.00',
    thesis: 'Breakout thesis',
    stats: '2.0s · 2 turns',
    mcp: [],
    ...overrides,
  };
}

test('computeExecutionCounts respects hideNoop and tracks noop separately', () => {
  const records = [
    rec({ id: 'r1', tags: ['target_exit'] }),
    rec({ id: 'r2', tags: ['keep'] }),
    rec({ id: 'r3', tags: ['target_exit', 'clamped_blocked'] }),
    rec({ id: 'r4', lane: 'L1', tags: ['l0_screen'] }),
    rec({ id: 'r5', tags: ['noop'], isNoop: true }),
  ];
  assert.deepEqual(computeExecutionCounts(records, true), {
    all: 4,
    target_exit: 2,
    clamped_blocked: 1,
    keep: 1,
    l0_screen: 1,
    noop: 1,
  });
  assert.equal(computeExecutionCounts(records, false).all, 5);
});

test('extractSymbols splits multi-symbol strings, ignores ellipsis, and sorts uniquely', () => {
  const records = [
    rec({ sym: 'NVDA, AAPL, …' }),
    rec({ sym: 'AAPL' }),
    rec({ sym: 'MSFT, AVGO, ...' }),
    rec({ sym: '' }),
  ];
  assert.deepEqual(extractSymbols(records), ['AAPL', 'AVGO', 'MSFT', 'NVDA']);
});

test('filterExecutions filters by hideNoop, tag bucket, and symbol token', () => {
  const records = [
    rec({ id: 'r1', sym: 'NVDA', tags: ['target_exit'] }),
    rec({ id: 'r2', sym: 'AAPL, NVDA', tags: ['clamped_blocked'] }),
    rec({ id: 'r3', sym: 'NVDA', tags: ['noop'], isNoop: true }),
  ];
  assert.deepEqual(
    filterExecutions(records, { filter: 'all', symbol: 'NVDA', hideNoop: true }).map((r) => r.id),
    ['r1', 'r2'],
  );
  assert.deepEqual(
    filterExecutions(records, { filter: 'all', symbol: 'NVDA', hideNoop: false }).map((r) => r.id),
    ['r1', 'r2', 'r3'],
  );
  assert.deepEqual(
    filterExecutions(records, { filter: 'clamped_blocked', symbol: 'AAPL', hideNoop: true }).map((r) => r.id),
    ['r2'],
  );
});

test('pickDefaultExpandedId skips noop records when material events exist', () => {
  const records = [
    rec({ id: 'noop-1', tags: ['noop'], isNoop: true }),
    rec({ id: 'trade-1', tags: ['target_exit'], isNoop: false }),
  ];
  assert.equal(pickDefaultExpandedId(records), 'trade-1');
  assert.equal(pickDefaultExpandedId([records[0]]), 'noop-1');
  assert.equal(pickDefaultExpandedId([]), null);
});

test('renderLedgerHtml escapes untrusted strings and marks expanded row and plan diffs', () => {
  const html = renderLedgerHtml(
    [
      rec({
        id: 'r<script>',
        sym: 'AAPL',
        headline: '<b>Headline</b>',
        thesis: '<img src=x onerror=alert(1)>',
        planDiffs: [
          {
            symbol: 'AAPL',
            planId: 7,
            prevStance: 'WATCH',
            stance: 'TARGET',
            prevWeight: 0,
            requestedWeight: 18,
            approvedWeight: 15,
            prevStop: null,
            stop: 95,
            tp: 110,
            adjustments: ['clamped <18%>'],
          },
        ],
      }),
    ],
    { expandedIds: new Set(['r<script>']), expandedMcpIds: new Set() },
  );
  assert.ok(!html.includes('<script>'));
  assert.ok(!html.includes('<img src=x'));
  assert.ok(html.includes('&lt;b&gt;Headline&lt;/b&gt;'));
  assert.ok(html.includes('aria-expanded="true"'));
  assert.ok(html.includes('18.0% req → 15.0% approved'));
  assert.ok(html.includes('clamped &lt;18%&gt;'));
});
