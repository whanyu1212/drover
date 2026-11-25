/** Pure Workspace metric calculations and formatting helpers. */

import type { RiskMode } from '../data/terminalData';

/**
 * Map portfolio risk mode and day P&L % onto the 3-zone Risk Circuit bar:
 *  - [0%, 18%): HALTED (<= haltPct, default -3.5%)
 *  - [18%, 46%): DEFENSIVE (haltPct .. defensivePct, default -3.5% .. -2.0%)
 *  - [46%, 100%]: NORMAL (> defensivePct up to +3.0%)
 */
export function computeRiskCursorPct(
  mode: RiskMode | null,
  dayPnlPct: number | null,
  defensivePct = -2.0,
  haltPct = -3.5,
): number | null {
  if (mode === null) return null;
  if (dayPnlPct === null || !Number.isFinite(dayPnlPct)) {
    if (mode === 'HALTED') return 8;
    if (mode === 'DEFENSIVE') return 32;
    return 78;
  }
  const halt = Number.isFinite(haltPct) && haltPct < 0 ? haltPct : -3.5;
  const def = Number.isFinite(defensivePct) && defensivePct > halt && defensivePct < 0 ? defensivePct : -2.0;

  if (mode === 'HALTED' || dayPnlPct <= halt) {
    const floor = halt - 2.0;
    const t = Math.max(0, Math.min(1, (dayPnlPct - floor) / (halt - floor)));
    return Math.round(2 + t * 14);
  }
  if (mode === 'DEFENSIVE' || dayPnlPct <= def) {
    const t = Math.max(0, Math.min(1, (dayPnlPct - halt) / (def - halt)));
    return Math.round(20 + t * 24);
  }
  const ceiling = 3.0;
  const t = Math.max(0, Math.min(1, (dayPnlPct - def) / (ceiling - def)));
  return Math.round(48 + t * 48);
}

/** Compute signed % distance from last price to stop (negative when stop is below last). */
export function computeStopDistancePct(
  stop: number | null,
  last: number | null,
  precomputed?: number | null,
): number | null {
  if (precomputed !== undefined && precomputed !== null && Number.isFinite(precomputed)) {
    return precomputed;
  }
  if (stop === null || last === null || !Number.isFinite(stop) || !Number.isFinite(last) || last <= 0) {
    return null;
  }
  return ((stop - last) / last) * 100;
}

/** Format stop distance percentage for compact display under the risk ruler. */
export function formatStopDistance(distPct: number | null): string {
  if (distPct === null || !Number.isFinite(distPct)) return '';
  if (distPct >= 0) return 'AT / ABOVE STOP';
  return `−${Math.abs(distPct).toFixed(1)}% to stop`;
}

/** Truncate thesis text cleanly to a single-line preview. */
export function truncateThesis(thesis: string, maxLen = 88): string {
  const clean = thesis.replace(/\s+/g, ' ').trim();
  if (!clean || clean === 'No active plan') return '';
  if (clean.length <= maxLen) return clean;
  return `${clean.slice(0, Math.max(1, maxLen - 1)).trimEnd()}…`;
}
