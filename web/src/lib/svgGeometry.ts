/** Pure SVG geometry helpers for sparklines, equity charts, price rulers, and allocation rings. */

import type { ChartSeries, EquityTick } from '../data/terminalData';

export interface ProjectedPoint extends EquityTick {
  x: number;
  yEq: number;
  ySpy: number;
  yExp: number;
  eqRet: number;
}

export interface RulerPositions {
  stopPct: number;
  lastPct: number;
  watchPct: number;
  tpPct: number;
  bandLeftPct: number | null;
  bandWidthPct: number | null;
}

export interface DonutArc {
  sym: string;
  weight: number;
  color: string;
  dashArray: string;
  dashOffset: number;
}

function clampPct(value: number): number {
  return Math.max(2, Math.min(98, value));
}

/** Format a numeric series into SVG polyline point coordinates. */
export function polylinePoints(values: readonly number[], width: number, height: number, pad = 2): string {
  if (values.length === 0) return '';
  const min = Math.min(...values);
  const max = Math.max(...values);
  const span = max - min || 1;
  const xDenom = Math.max(1, values.length - 1);
  return values
    .map((v, i) => {
      const x = pad + (i / xDenom) * (width - pad * 2);
      const y = height - pad - ((v - min) / span) * (height - pad * 2);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(' ');
}

/** Project equity, SPY benchmark, and exposure ticks onto chart SVG coordinates. */
export function projectEquitySeries(series: ChartSeries): ProjectedPoint[] {
  const { points, yMin, yMax } = series;
  if (points.length === 0) return [];
  const x0 = 56;
  const x1 = 746;
  const y0 = 10;
  const y1 = 186;
  const expTop = 213;
  const expBot = 263;
  const expMax = 65;
  const baseEq = points[0].eq;
  const eqSpan = yMax - yMin || 1;
  const xDenom = Math.max(1, points.length - 1);

  return points.map((p, i) => {
    const x = x0 + (i / xDenom) * (x1 - x0);
    const yEq = y1 - ((p.eq - yMin) / eqSpan) * (y1 - y0);
    const spyEq = baseEq * (1 + (p.spyRet ?? 0) / 100);
    const ySpy = y1 - ((spyEq - yMin) / eqSpan) * (y1 - y0);
    const yExp = expBot - (Math.min(p.exp ?? 0, expMax) / expMax) * (expBot - expTop);
    const eqRet = ((p.eq - baseEq) / baseEq) * 100;
    return { ...p, x, yEq, ySpy, yExp, eqRet };
  });
}

/** Compute percentage offsets along a SymbolPlan horizontal price ruler. */
export function computeRulerPositions(
  stop: number,
  last: number,
  watch: number,
  tp: number,
  band: readonly [number, number] | null,
): RulerPositions {
  const vals = [stop, last, watch, tp];
  if (band) vals.push(band[0], band[1]);
  const minP = Math.min(...vals) * 0.996;
  const maxP = Math.max(...vals) * 1.004;
  const span = maxP - minP || 1;
  const pct = (price: number): number => clampPct(((price - minP) / span) * 100);

  const bandLeftPct = band ? pct(band[0]) : null;
  const bandWidthPct = band ? Math.max(3, pct(band[1]) - pct(band[0])) : null;
  return {
    stopPct: pct(stop),
    lastPct: pct(last),
    watchPct: pct(watch),
    tpPct: pct(tp),
    bandLeftPct,
    bandWidthPct,
  };
}

/** Compute SVG stroke-dasharray arcs for an allocation donut ring. */
export function computeDonutArcs(
  weights: readonly { sym: string; weight: number; color: string }[],
  radius: number,
): DonutArc[] {
  const circumference = 2 * Math.PI * radius;
  let offset = 0;
  return weights.map((item) => {
    const len = (item.weight / 100) * circumference;
    const arc: DonutArc = {
      sym: item.sym,
      weight: item.weight,
      color: item.color,
      dashArray: `${Math.max(1, len - 1.5).toFixed(2)} ${circumference.toFixed(2)}`,
      dashOffset: -offset,
    };
    offset += len;
    return arc;
  });
}

/** Format equity ticks in dollars without collapsing small accounts into millions. */
export function formatEquityAxisLabel(value: number): string {
  return `$${value.toLocaleString('en-US', { maximumFractionDigits: 2 })}`;
}
