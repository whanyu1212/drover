import assert from 'node:assert/strict';
import { test } from 'node:test';
import { formatAvailablePriceLevels } from './priceLevels.ts';

test('keeps stop without optional levels', () => {
  const text = formatAvailablePriceLevels({ stop: 95, last: 100, watch: null, tp: null, band: [99, 101] });
  assert.match(text, /Stop \$95\.00/);
  assert.match(text, /Limit \$99\.00–\$101\.00/);
  assert.match(text, /Last \$100\.00/);
  assert.doesNotMatch(text, /Watch|Take profit|unavailable/);
});

test('keeps levels without quote', () => {
  assert.equal(formatAvailablePriceLevels({ stop: 95, last: null, watch: 102, tp: 110, band: null }),
    'Stop $95.00 · Watch $102.00 · Take profit $110.00');
});

test('identifies wholly missing levels', () => {
  assert.equal(formatAvailablePriceLevels({ stop: null, last: null, watch: null, tp: null, band: null }),
    'Price levels unavailable');
});
