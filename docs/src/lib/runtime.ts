/**
 * Slide 04: an illustrative, looping picture of the hybrid runtime. One clock
 * drives Lane 0's poll bars, the AI lane's events, the packets on each wire,
 * the whiteboard chips and the log, so every log line matches something moving
 * in the diagram.
 */

/** Milliseconds on screen per 5 s poll: the picture runs at 4x real time. */
const BEAT_MS = 1250;
/** Pixels per poll on both lanes, which share one time axis. */
const BEAT_PX = 28;
/** Where both lanes meet "now", in SVG units. */
const NOW_X = 530;
/** Lane 0's baseline, in SVG units; bars grow up from it. */
const BAR_BASE_Y = 104;
/** Polls between AI events. */
const EVENT_EVERY = 4;
/** Market time of beat 0: 09:45:00 ET, in seconds since midnight. */
const MARKET_START = 9 * 3600 + 45 * 60;
const SECONDS_PER_BEAT = 5;
const MAX_LOG_LINES = 14;
/** The still frame (reduced motion) and the animation start: an agent is mid-review. */
const START_BEAT = 4.45;

type LogTag = 'lane0' | 'trigger' | 'tools';

interface LogLine {
  /** Time on screen, in ms. */
  at: number;
  /** Market time, in seconds since midnight. */
  time: number;
  tag: LogTag;
  text: string;
}

interface RuntimeEvent {
  label: string;
  trigger: string;
  plan: string;
  /** What Lane 0 prints on the two polls after the plan lands, if anything. */
  follow: readonly [string | null, string | null];
}

/** One event per whiteboard chip, in chip order. Symbols and prices are illustrative. */
const events: readonly RuntimeEvent[] = [
  {
    label: 'price break',
    trigger: 'NVDA breaks $142 → Decision agent',
    plan: 'submit_plan NVDA stop 143.50 → risk ✓',
    follow: ['stops ok · NVDA stop now 143.50', null],
  },
  {
    label: 'volume 4×',
    trigger: 'AMD volume 4× → Decision agent',
    plan: 'submit_plan AMD TARGET 8% → risk ✓',
    follow: ['order AMD limit buy 120 @ 152.10', 'fill AMD 120 · stop armed'],
  },
  {
    label: 'news',
    trigger: 'MSFT news → Decision agent',
    plan: 'submit_plan MSFT EXIT → risk ✓',
    follow: [
      'order MSFT limit sell 40 @ 418.20',
      'fill MSFT 40 · position closed',
    ],
  },
];

const mod = (value: number, divisor: number): number =>
  ((value % divisor) + divisor) % divisor;

const eventIndex = (n: number): number => mod(n, events.length);

// eventIndex always lands inside the non-empty events list.
const eventAt = (n: number): RuntimeEvent => events[eventIndex(n)]!;

/** What Lane 0 prints on a poll in place of the routine line, if anything. */
function followAt(beat: number): string | null {
  const phase = mod(beat, EVENT_EVERY);
  if (phase !== 2 && phase !== 3) return null;
  return eventAt(Math.floor(beat / EVENT_EVERY)).follow[phase - 2];
}

/** Bar height for a poll; fixed per beat so a bar keeps it as it scrolls. */
const barHeight = (beat: number): number => 8 + mod(beat * 37 + 11, 23);

const formatClock = (seconds: number): string =>
  [Math.floor(seconds / 3600), Math.floor(seconds / 60) % 60, seconds % 60]
    .map((part) => String(part).padStart(2, '0'))
    .join(':');

/**
 * Everything the log prints for one beat. Lane 0 prints once per poll; an
 * event prints its trigger as it reaches "now" and its plan as the pulse lands
 * on the whiteboard.
 */
function linesForBeat(beat: number): LogLine[] {
  const second = MARKET_START + beat * SECONDS_PER_BEAT;
  const routine =
    mod(beat, 3) === 0 ? 'quotes · account synced' : 'quotes · 12 symbols';
  const lines: LogLine[] = [
    {
      at: beat * BEAT_MS,
      time: second,
      tag: 'lane0',
      text: followAt(beat) ?? routine,
    },
  ];
  if (mod(beat, EVENT_EVERY) === 0) {
    const event = eventAt(beat / EVENT_EVERY);
    lines.push(
      {
        at: beat * BEAT_MS + 1,
        time: second + 1,
        tag: 'trigger',
        text: event.trigger,
      },
      {
        at: (beat + 0.85) * BEAT_MS,
        time: second + 4,
        tag: 'tools',
        text: event.plan,
      },
    );
  }
  return lines;
}

/** Fraction of the way from `from` to `to`, or null outside that window. */
const progress = (at: number, from: number, to: number): number | null =>
  at >= from && at < to ? (at - from) / (to - from) : null;

/** The diagram and log elements that runtime.ts moves. */
interface RuntimeParts {
  bars: SVGLineElement[];
  markers: SVGGElement[];
  chips: SVGRectElement[];
  log: HTMLOListElement;
  glow: SVGRectElement;
  pulse: SVGCircleElement;
  wake: SVGPathElement;
  back: SVGPathElement;
  wireIn: SVGPathElement;
  wireOut: SVGPathElement;
  wireRead: SVGPathElement;
  packetIn: SVGCircleElement;
  packetOut: SVGCircleElement;
  packetRead: SVGCircleElement;
  ringLane: SVGCircleElement;
  ringEvents: SVGCircleElement;
}

function findParts(root: Element): RuntimeParts {
  const all = <T extends Element>(name: string): T[] =>
    Array.from(root.querySelectorAll<T>(`[data-part="${name}"]`));
  const one = <T extends Element>(name: string): T => {
    const element = root.querySelector<T>(`[data-part="${name}"]`);
    if (!element)
      throw new Error(`Runtime diagram is missing [data-part="${name}"]`);
    return element;
  };
  return {
    bars: all('bar'),
    markers: all('event'),
    chips: all('chip-hot'),
    log: one('log'),
    glow: one('glow'),
    pulse: one('pulse'),
    wake: one('wire-wake'),
    back: one('wire-return'),
    wireIn: one('wire-in'),
    wireOut: one('wire-out'),
    wireRead: one('wire-read'),
    packetIn: one('packet-in'),
    packetOut: one('packet-out'),
    packetRead: one('packet-read'),
    ringLane: one('ring-lane'),
    ringEvents: one('ring-events'),
  };
}

/** Shows `circle` at `fraction` along `path`, or hides it when null. */
function place(
  circle: SVGCircleElement,
  path: SVGPathElement,
  fraction: number | null,
): void {
  circle.setAttribute('opacity', fraction === null ? '0' : '1');
  if (fraction === null) return;
  const point = path.getPointAtLength(path.getTotalLength() * fraction);
  circle.setAttribute('cx', String(point.x));
  circle.setAttribute('cy', String(point.y));
}

function printLine(log: HTMLOListElement, line: LogLine, fresh: boolean): void {
  const item = document.createElement('li');
  if (line.tag !== 'lane0') item.classList.add('is-ai');
  if (fresh) item.classList.add('is-new');
  const time = document.createElement('time');
  time.textContent = formatClock(line.time);
  const tag = document.createElement('span');
  tag.className = line.tag === 'lane0' ? 'deck-log-lane' : 'deck-log-ai';
  tag.textContent = line.tag;
  const text = document.createElement('span');
  text.textContent = line.text;
  item.append(time, tag, text);
  log.append(item);
  while (log.children.length > MAX_LOG_LINES) log.firstElementChild?.remove();
}

/** Lane 0: one bar per poll, born at "now". */
function drawBars(bars: readonly SVGLineElement[], beats: number): void {
  const beat = Math.floor(beats);
  bars.forEach((bar, age) => {
    const x = String(NOW_X - (beats - beat + age) * BEAT_PX);
    bar.setAttribute('x1', x);
    bar.setAttribute('x2', x);
    bar.setAttribute('y2', String(BAR_BASE_Y - barHeight(beat - age)));
  });
}

/** Lanes 1 and 2: an event every EVENT_EVERY polls, hidden until "now". */
function drawEvents(markers: readonly SVGGElement[], beats: number): void {
  const latest = Math.floor(beats / EVENT_EVERY);
  markers.forEach((marker, index) => {
    const n = latest + 1 - index;
    const x = NOW_X - (beats - n * EVENT_EVERY) * BEAT_PX;
    marker.setAttribute('transform', `translate(${x} 0)`);
    marker.style.visibility = x > NOW_X + 0.5 ? 'hidden' : 'visible';
    const label = marker.querySelector('text');
    if (label) label.textContent = eventAt(n).label;
  });
}

/**
 * The latest event, in polls since it reached "now": to the agent (0-0.3), the
 * agent works (0.3-0.6), the plan comes back (0.6-0.85) and lands on the
 * whiteboard.
 */
function drawAgent(parts: RuntimeParts, since: number): void {
  const toAgent = progress(since, 0, 0.3);
  if (toAgent !== null) place(parts.pulse, parts.wake, toAgent);
  else place(parts.pulse, parts.back, progress(since, 0.6, 0.85));
  const fading = progress(since, 0.6, 0.8);
  let glow = 0;
  if (progress(since, 0.3, 0.6) !== null) glow = 1;
  else if (fading !== null) glow = 1 - fading;
  parts.glow.setAttribute('opacity', String(glow));
}

/**
 * Packets cross a wire only when something does: quotes arrive just before
 * each poll, an order leaves only when Lane 0 places one, and Drover Live reads
 * after each write.
 */
function drawPackets(parts: RuntimeParts, beats: number): void {
  const within = beats - Math.floor(beats);
  const ordering = followAt(Math.floor(beats))?.startsWith('order') ?? false;
  place(parts.packetIn, parts.wireIn, progress(within, 0.7, 1));
  place(
    parts.packetOut,
    parts.wireOut,
    ordering ? progress(within, 0.05, 0.35) : null,
  );
  place(parts.packetRead, parts.wireRead, progress(within, 0.1, 0.45));
}

/** Whiteboard chips: purple as a plan lands, green as Lane 0 acts on it. */
function drawChips(chips: readonly SVGRectElement[], beats: number): void {
  const flash = (n: number, kind: 'is-plan' | 'is-act', at: number): void => {
    const chip = chips[eventIndex(n)];
    chip?.setAttribute('class', `chip-hot ${kind}`);
    chip?.setAttribute('opacity', String(1 - at));
  };
  chips.forEach((chip) => chip.setAttribute('opacity', '0'));
  const beat = Math.floor(beats);
  const latest = Math.floor(beats / EVENT_EVERY);
  const landed = progress(beats - latest * EVENT_EVERY, 0.85, 1.65);
  if (landed !== null) flash(latest, 'is-plan', landed);
  const acted = followAt(beat) ? progress(beats - beat, 0, 0.8) : null;
  if (acted !== null) flash(Math.floor(beat / EVENT_EVERY), 'is-act', acted);
}

/** "now": a ring leaves the green dot each poll and the purple dot each event. */
function drawRings(parts: RuntimeParts, beats: number): void {
  const within = beats - Math.floor(beats);
  parts.ringLane.setAttribute('r', String(3.5 + 9 * within));
  parts.ringLane.setAttribute('opacity', String(0.8 * (1 - within)));
  const since = beats - Math.floor(beats / EVENT_EVERY) * EVENT_EVERY;
  const ripple = Math.min(since, 1);
  parts.ringEvents.setAttribute('r', String(3.5 + 12 * ripple));
  parts.ringEvents.setAttribute('opacity', String(0.9 * (1 - ripple)));
}

function drawFrame(parts: RuntimeParts, t: number): void {
  const beats = t / BEAT_MS;
  drawBars(parts.bars, beats);
  drawEvents(parts.markers, beats);
  drawAgent(parts, beats - Math.floor(beats / EVENT_EVERY) * EVENT_EVERY);
  drawPackets(parts, beats);
  drawChips(parts.chips, beats);
  drawRings(parts, beats);
}

/** Starts the slide 04 runtime diagram, if the page has one. */
export function setupRuntime(): void {
  const root = document.querySelector<HTMLElement>('[data-runtime]');
  if (!root) return;
  const slide = root.closest<HTMLElement>('.deck-slide');
  if (!slide) throw new Error('Runtime diagram must sit inside a .deck-slide');
  const parts = findParts(root);

  // Start with a full log, then advance on a clock that only moves while the
  // slide is showing.
  let t = START_BEAT * BEAT_MS;
  const queue: LogLine[] = [];
  for (let beat = -MAX_LOG_LINES; beat <= Math.ceil(START_BEAT); beat += 1)
    queue.push(...linesForBeat(beat));
  let nextBeat = Math.ceil(START_BEAT) + 1;
  const flush = (fresh: boolean): void => {
    queue.sort((a, b) => a.at - b.at);
    for (let line = queue[0]; line && line.at <= t; line = queue[0]) {
      queue.shift();
      printLine(parts.log, line, fresh);
    }
  };
  flush(false);
  drawFrame(parts, t);

  const desktop = matchMedia('(min-width: 761px)');
  const still = matchMedia('(prefers-reduced-motion: reduce)');
  let frameId = 0;
  let last = 0;

  const frame = (now: number): void => {
    // Cap each step so a long pause resumes smoothly instead of flooding the log.
    t += Math.min(now - last, 100);
    last = now;
    for (; nextBeat * BEAT_MS <= t + BEAT_MS; nextBeat += 1)
      queue.push(...linesForBeat(nextBeat));
    flush(true);
    drawFrame(parts, t);
    frameId = requestAnimationFrame(frame);
  };

  const update = (): void => {
    const showing =
      desktop.matches &&
      !still.matches &&
      document.visibilityState === 'visible' &&
      slide.classList.contains('is-current');
    if (showing && !frameId) {
      last = performance.now();
      frameId = requestAnimationFrame(frame);
    } else if (!showing && frameId) {
      cancelAnimationFrame(frameId);
      frameId = 0;
    }
  };

  new MutationObserver(update).observe(slide, {
    attributes: true,
    attributeFilter: ['class'],
  });
  desktop.addEventListener('change', update);
  still.addEventListener('change', update);
  document.addEventListener('visibilitychange', update);
  update();
}
