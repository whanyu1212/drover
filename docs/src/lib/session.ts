/**
 * Slide 06: one illustrative trading session for NVDA, from the open to the close. The data
 * matches slide 05 (plan #41: 12%, stop $138.80, BUY 843 @ $142.41); swapping in a recorded
 * session means replacing `pricePoints`, `stops`, `moments` and `heldMinutes`.
 */

/** Minutes from the 09:30 open to the 16:00 close. */
export const SESSION_MINUTES = 390;
/** Seconds per playhead sweep, and the share of it spent crossing the day. */
export const SWEEP_SECONDS = 14;
const SWEEP_SHARE = 0.9;

/** Chart canvas, in SVG units; the SVG stretches to its box. */
export const CHART_WIDTH = 1000;
export const CHART_HEIGHT = 200;
const PLOT_TOP = 14;
const PLOT_BOTTOM = 186;
const PRICE_HIGH = 148;
const PRICE_LOW = 137.8;

/** Key prices through the session: [minutes after the open, price]. Illustrative. */
const pricePoints: ReadonlyArray<readonly [number, number]> = [
  [0, 139.6], [10, 139.2], [20, 139.1], [35, 141.8], [42, 142.41], [55, 143.4],
  [75, 144.2], [95, 144.9], [120, 144.6], [160, 145.4], [200, 146.3], [225, 147.1],
  [240, 146.6], [255, 145.6], [270, 144.4], [282, 143.9], [290, 143.4], [300, 142.8],
  [330, 142.3], [360, 142.9], [375, 143.1], [390, 143.0],
];

/** The stop the code enforces: [from minute, price], ending when the position closes. */
export const stops: ReadonlyArray<readonly [number, number]> = [
  [42, 138.8],
  [240, 143.5],
];

/** Minutes the position is held: entry fill to the stop exit. */
export const heldMinutes = { from: 42, to: 290 } as const;
export const watchLevel = 142;
export const gridPrices: readonly number[] = [140, 142, 144, 146];

export type Actor = 'ai' | 'code';

export interface SessionMoment {
  id: string;
  n: number;
  minute: number;
  price: number;
  actor: Actor;
}

/** Moments marked on the chart; each one's card is in index.astro. */
export const moments: readonly SessionMoment[] = [
  { id: 'entry', n: 2, minute: 42, price: 142.41, actor: 'ai' },
  { id: 'trail', n: 3, minute: 240, price: 146.6, actor: 'ai' },
  { id: 'exit', n: 4, minute: 290, price: 143.4, actor: 'code' },
];

export const axisTicks: ReadonlyArray<{ minute: number; label: string; note?: string }> = [
  { minute: 0, label: '09:30', note: 'open' },
  { minute: 35, label: '10:05', note: 'screen' },
  { minute: 150, label: '12:00' },
  { minute: 270, label: '14:00' },
  { minute: 390, label: '15:45 · 16:00', note: 'gate · close' },
];

export const xOf = (minute: number): number =>
  (minute / SESSION_MINUTES) * CHART_WIDTH;

export const yOf = (price: number): number =>
  PLOT_TOP +
  ((PRICE_HIGH - price) / (PRICE_HIGH - PRICE_LOW)) * (PLOT_BOTTOM - PLOT_TOP);

/** Horizontal position as a share of the chart, for HTML overlays. */
export const leftPct = (minute: number): string =>
  `${((minute / SESSION_MINUTES) * 100).toFixed(2)}%`;

/** Vertical position as a share of the chart, for HTML overlays. */
export const topPct = (price: number): string =>
  `${((yOf(price) / CHART_HEIGHT) * 100).toFixed(2)}%`;

function priceAt(minute: number): number {
  const next = pricePoints.findIndex(([m]) => m >= minute);
  if (next <= 0) return pricePoints[0]![1];
  const [m0, p0] = pricePoints[next - 1]!;
  const [m1, p1] = pricePoints[next]!;
  return p0 + ((p1 - p0) * (minute - m0)) / (m1 - m0);
}

/** Small, fixed texture between key prices so the line reads as a market, not a ruler. */
function texture(minute: number): number {
  if (pricePoints.some(([m]) => m === minute)) return 0;
  return (((minute * 37) % 11) - 5) * 0.035;
}

/** A smooth path through `points` (Catmull-Rom drawn as cubic Béziers). */
function smoothPath(points: ReadonlyArray<readonly [number, number]>): string {
  const at = (i: number): readonly [number, number] =>
    points[Math.max(0, Math.min(points.length - 1, i))]!;
  const fmt = (n: number): string => n.toFixed(1);
  let d = `M${fmt(at(0)[0])} ${fmt(at(0)[1])}`;
  for (let i = 0; i < points.length - 1; i += 1) {
    const [p0, p1, p2, p3] = [at(i - 1), at(i), at(i + 1), at(i + 2)];
    const c1x = p1[0] + (p2[0] - p0[0]) / 6;
    const c1y = p1[1] + (p2[1] - p0[1]) / 6;
    const c2x = p2[0] - (p3[0] - p1[0]) / 6;
    const c2y = p2[1] - (p3[1] - p1[1]) / 6;
    d += ` C${fmt(c1x)} ${fmt(c1y)}, ${fmt(c2x)} ${fmt(c2y)}, ${fmt(p2[0])} ${fmt(p2[1])}`;
  }
  return d;
}

const samples: Array<readonly [number, number]> = [];
for (let minute = 0; minute <= SESSION_MINUTES; minute += 5)
  samples.push([xOf(minute), yOf(priceAt(minute) + texture(minute))]);

export const pricePath = smoothPath(samples);
export const areaPath = `${pricePath} L${CHART_WIDTH} ${CHART_HEIGHT} L0 ${CHART_HEIGHT} Z`;
/** The stop as a step line: flat while unchanged, a vertical jump each time it moves. */
function stepPath(): string {
  let d = '';
  stops.forEach(([minute, price], i) => {
    const y = yOf(price).toFixed(1);
    d += i === 0 ? `M${xOf(minute)} ${y}` : ` V${y}`;
    d += ` H${xOf(stops[i + 1]?.[0] ?? heldMinutes.to)}`;
  });
  return d;
}

export const stopPath = stepPath();

/** Where each stop's label sits: mid-segment, or just past the jump for a short segment. */
export const stopLabels = stops.map(([minute, price], i) => {
  const end = stops[i + 1]?.[0] ?? heldMinutes.to;
  const short = end - minute < 90;
  return { price, minute: short ? minute + 3 : (minute + end) / 2, above: short };
});

/**
 * CSS that lights each moment as the playhead reaches it and keeps it lit until the sweep
 * restarts. Generated because each moment's start depends on its time in the session.
 */
export const revealCss = [
  `@keyframes deck-session-sweep { 0% { left: 0%; } ${SWEEP_SHARE * 100}%, 100% { left: 100%; } }`,
  `.deck-session-veil, .deck-session-playhead { animation: deck-session-sweep ${SWEEP_SECONDS}s linear infinite; }`,
  ...moments.map(({ id, minute }) => {
    const at = (minute / SESSION_MINUTES) * SWEEP_SHARE * 100;
    return (
      `@keyframes deck-session-${id} { 0%, ${at.toFixed(1)}% { opacity: 0.38; } ` +
      `${(at + 1.2).toFixed(1)}%, 97% { opacity: 1; } 100% { opacity: 0.38; } }\n` +
      `.deck-session [data-moment="${id}"] { animation: deck-session-${id} ${SWEEP_SECONDS}s linear infinite; }`
    );
  }),
].join('\n');
