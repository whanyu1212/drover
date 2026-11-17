/** Shared client-side snapshot registry between TerminalLayout and active view pages. */

import type { TerminalSnapshot } from './sseStatus';

export type SnapshotConsumer = (snapshot: TerminalSnapshot) => boolean;

let activeConsumer: SnapshotConsumer | null = null;
let lastSnapshot: TerminalSnapshot | null = null;
let deferredLiveHook: ((snapshot: TerminalSnapshot) => void) | null = null;

/** Register the current page's live snapshot consumer, replaying any buffered snapshot. */
export function registerSnapshotConsumer(consumer: SnapshotConsumer): () => void {
  activeConsumer = consumer;
  if (lastSnapshot && consumer(lastSnapshot) && deferredLiveHook) {
    deferredLiveHook(lastSnapshot);
  }
  return () => {
    if (activeConsumer === consumer) activeConsumer = null;
  };
}

/** Register a hook invoked when a deferred consumer accepts the buffered snapshot. */
export function setDeferredLiveHook(onLive: (snapshot: TerminalSnapshot) => void): void {
  deferredLiveHook = onLive;
}

/** Dispatch an incoming validated SSE snapshot to the mounted page consumer. */
export function dispatchSnapshot(snapshot: TerminalSnapshot): boolean {
  lastSnapshot = snapshot;
  if (!activeConsumer) return false;
  return activeConsumer(snapshot);
}
