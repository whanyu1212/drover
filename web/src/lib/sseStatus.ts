/** Optional SSE bridge with silent fallback to Mock / Replay mode when offline. */

export type SseConnectionState = 'mock' | 'connecting' | 'live' | 'fallback';

/**
 * Connect to FastAPI read-only `/api/stream` if `apiUrl` is configured.
 * Returns a cleanup callback; immediately settles into `mock` mode when unset.
 */
export function connectOptionalSse(
  apiUrl: string,
  onStatus: (state: SseConnectionState, detail: string) => void,
  onSnapshot?: (payload: unknown) => void,
): () => void {
  const base = apiUrl.trim().replace(/\/$/, '');
  if (!base || typeof EventSource === 'undefined') {
    onStatus('mock', 'MOCK · REPLAY READY');
    return () => {};
  }

  onStatus('connecting', 'SSE CONNECTING…');
  const source = new EventSource(`${base}/api/stream`);

  source.onopen = () => {
    onStatus('live', 'LIVE SSE · FASTAPI');
  };

  source.onmessage = (event) => {
    onStatus('live', 'LIVE SSE · FASTAPI');
    if (!onSnapshot) return;
    try {
      onSnapshot(JSON.parse(event.data));
    } catch {
      // Ignore malformed heartbeat payloads while keeping connection live.
    }
  };

  source.onerror = () => {
    source.close();
    onStatus('fallback', 'OFFLINE · REPLAY FALLBACK');
  };

  return () => {
    source.close();
  };
}
