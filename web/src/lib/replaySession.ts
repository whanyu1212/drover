/** Recorded-session replay parser and deterministic playback controller. */

import { parseTerminalSnapshot, type TerminalSnapshot } from './sseStatus.ts';

export type ReplaySpeed = 1 | 2 | 4;

export interface ReplayFrame {
  caption: string;
  highlight?: string;
  snapshot: TerminalSnapshot;
}

export interface ReplayBundle {
  schemaVersion: 1;
  sessionId: string;
  title: string;
  sessionDate: string;
  description: string;
  frames: readonly ReplayFrame[];
}

export interface ReplayState {
  playing: boolean;
  index: number;
  total: number;
  speed: ReplaySpeed;
  frame: ReplayFrame;
}

export interface ReplayRuntime {
  schedule(callback: () => void, delay: number): ReturnType<typeof setTimeout>;
  cancel(timer: ReturnType<typeof setTimeout>): void;
}

export interface ReplayController {
  play(): void;
  pause(): void;
  togglePlay(): void;
  seek(nextIndex: number): void;
  step(delta: number): void;
  setSpeed(nextSpeed: ReplaySpeed): void;
  getState(): ReplayState;
  destroy(): void;
}

export const BASE_FRAME_INTERVAL_MS = 2400;

function isObject(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function isNonEmptyStr(value: unknown): value is string {
  return typeof value === 'string' && value.trim().length > 0;
}

function isValidFrame(value: unknown): value is ReplayFrame {
  if (!isObject(value)) return false;
  if (!isNonEmptyStr(value.caption)) return false;
  if (value.highlight !== undefined && typeof value.highlight !== 'string') return false;
  return parseTerminalSnapshot(value.snapshot) !== null;
}

/** Validate an untrusted JSON payload into a typed ReplayBundle. */
export function parseReplayBundle(raw: unknown): ReplayBundle | null {
  if (!isObject(raw) || raw.schemaVersion !== 1) return null;
  if (!isNonEmptyStr(raw.sessionId) || !isNonEmptyStr(raw.title) || !isNonEmptyStr(raw.description)) {
    return null;
  }
  if (
    typeof raw.sessionDate !== 'string' ||
    !/^\d{4}-\d{2}-\d{2}$/.test(raw.sessionDate) ||
    !Number.isFinite(Date.parse(`${raw.sessionDate}T00:00:00Z`))
  ) {
    return null;
  }
  if (!Array.isArray(raw.frames) || raw.frames.length === 0) return null;
  if (!raw.frames.every(isValidFrame)) return null;
  return raw as unknown as ReplayBundle;
}

/** Validate and clamp frame indices safely, avoiding NaN propagation. */
function clampFrameIndex(rawIndex: number, total: number, fallback: number): number {
  if (!Number.isFinite(rawIndex)) return fallback;
  return Math.max(0, Math.min(total - 1, Math.trunc(rawIndex)));
}

/** Create a deterministic playback controller for a validated replay bundle. */
export function createReplayController(
  bundle: ReplayBundle,
  onState: (state: ReplayState) => void,
  runtime: ReplayRuntime = {
    schedule: (callback, delay) => globalThis.setTimeout(callback, delay),
    cancel: (timer) => globalThis.clearTimeout(timer),
  },
  initial?: { index?: number; speed?: ReplaySpeed },
): ReplayController {
  const total = bundle.frames.length;
  let playing = false;
  let index = clampFrameIndex(initial?.index ?? 0, total, 0);
  let speed: ReplaySpeed = initial?.speed === 2 || initial?.speed === 4 ? initial.speed : 1;
  let timer: ReturnType<typeof setTimeout> | undefined;
  let destroyed = false;

  const clearTimer = () => {
    if (timer !== undefined) {
      runtime.cancel(timer);
      timer = undefined;
    }
  };

  const getState = (): ReplayState => ({
    playing,
    index,
    total,
    speed,
    frame: bundle.frames[index],
  });

  const emit = () => {
    if (!destroyed) onState(getState());
  };

  const scheduleNext = () => {
    clearTimer();
    if (!playing || destroyed || index >= total - 1) return;
    timer = runtime.schedule(() => {
      timer = undefined;
      if (!playing || destroyed) return;
      index = Math.min(total - 1, index + 1);
      if (index >= total - 1) {
        playing = false;
      }
      emit();
      if (playing) scheduleNext();
    }, Math.round(BASE_FRAME_INTERVAL_MS / speed));
  };

  const pause = () => {
    clearTimer();
    playing = false;
    emit();
  };

  const play = () => {
    if (destroyed) return;
    if (total <= 1) {
      clearTimer();
      playing = false;
      index = 0;
      emit();
      return;
    }
    if (index >= total - 1) {
      index = 0;
    }
    playing = true;
    emit();
    scheduleNext();
  };

  const seek = (nextIndex: number) => {
    if (destroyed || !Number.isFinite(nextIndex)) return;
    index = clampFrameIndex(nextIndex, total, index);
    if (playing && index >= total - 1) {
      playing = false;
      clearTimer();
    }
    emit();
    if (playing) scheduleNext();
  };

  const step = (delta: number) => {
    seek(index + delta);
  };

  const setSpeed = (nextSpeed: ReplaySpeed) => {
    if (destroyed) return;
    speed = nextSpeed;
    emit();
    if (playing) scheduleNext();
  };

  const togglePlay = () => {
    if (playing) pause();
    else play();
  };

  const destroy = () => {
    destroyed = true;
    playing = false;
    clearTimer();
  };

  return {
    play,
    pause,
    togglePlay,
    seek,
    step,
    setSpeed,
    getState,
    destroy,
  };
}
