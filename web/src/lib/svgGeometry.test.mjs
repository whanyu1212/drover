import assert from 'node:assert/strict';
import { test } from 'node:test';
import { formatEquityAxisLabel } from './svgGeometry.ts';

test('small equity ticks stay distinct', () => {
  assert.deepEqual([9900, 10000, 10100].map(formatEquityAxisLabel), ['$9,900', '$10,000', '$10,100']);
});

test('retains cents in narrow ranges', () => {
  assert.deepEqual([10000.01, 10000.02].map(formatEquityAxisLabel), ['$10,000.01', '$10,000.02']);
});
