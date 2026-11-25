import assert from 'node:assert/strict';
import { test } from 'node:test';
import {
  computeRiskCursorPct,
  computeStopDistancePct,
  formatStopDistance,
  truncateThesis,
} from './workspaceMetrics.ts';

test('computeRiskCursorPct maps modes and dayPnlPct into expected zones', () => {
  assert.equal(computeRiskCursorPct(null, null), null);
  assert.equal(computeRiskCursorPct('NORMAL', null), 78);
  assert.equal(computeRiskCursorPct('DEFENSIVE', null), 32);
  assert.equal(computeRiskCursorPct('HALTED', null), 8);

  const normalPos = computeRiskCursorPct('NORMAL', 1.2, -2.0, -3.5);
  assert.ok(normalPos !== null && normalPos > 50 && normalPos <= 96);

  const defMid = computeRiskCursorPct('DEFENSIVE', -2.75, -2.0, -3.5);
  assert.ok(defMid !== null && defMid >= 20 && defMid <= 44);

  const haltedLow = computeRiskCursorPct('HALTED', -4.2, -2.0, -3.5);
  assert.ok(haltedLow !== null && haltedLow >= 2 && haltedLow <= 16);
});

test('computeStopDistancePct and formatStopDistance handle live and fallback values', () => {
  assert.equal(computeStopDistancePct(95, 100), -5);
  assert.equal(computeStopDistancePct(95, 100, -4.8), -4.8);
  assert.equal(computeStopDistancePct(null, 100), null);
  assert.equal(formatStopDistance(-2.54), '−2.5% to stop');
  assert.equal(formatStopDistance(0), 'AT / BELOW STOP');
  assert.equal(formatStopDistance(1.2), 'AT / BELOW STOP');
  assert.equal(formatStopDistance(null), '');
});

test('truncateThesis collapses whitespace and skips empty placeholder', () => {
  assert.equal(truncateThesis('No active plan'), '');
  assert.equal(truncateThesis('  Short   thesis  '), 'Short thesis');
  const truncated = truncateThesis('A'.repeat(100), 20);
  assert.equal(truncated.length, 20);
  assert.ok(truncated.endsWith('…'));
});
