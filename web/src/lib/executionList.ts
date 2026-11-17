/** Client-side rendering and filter counts for Execution & MCP cards. */

import type { ExecutionRecord, McpCallTrace } from '../data/terminalData';
import { escapeHtml } from './htmlEscape';

export interface ExecutionCounts {
  all: number;
  target_exit: number;
  keep: number;
  clamped_blocked: number;
}

const VALID_TONES = new Set(['emerald', 'amber', 'crimson']);

function renderMcpRow(trace: McpCallTrace): string {
  const ms = Number.isFinite(trace.ms) ? Math.max(0, trace.ms) : 0;
  const pct = Math.max(4, Math.min(100, (ms / 150) * 100));
  const clr = ms <= 10 ? 'var(--qt-emerald)' : 'var(--qt-cyan)';
  return `
    <div class="qt-mcp-row">
      <span class="text-fg" style="overflow: hidden; text-overflow: ellipsis; white-space: nowrap;">${escapeHtml(trace.tool)}</span>
      <span class="text-muted">${escapeHtml(trace.src)}</span>
      <div class="qt-latency-track">
        <div style="height: 100%; border-radius: 999px; width: ${pct.toFixed(0)}%; background: ${clr};"></div>
      </div>
      <span style="text-align: right; font-weight: 700; color: ${clr};">${ms} ms</span>
    </div>`;
}

function renderCard(record: ExecutionRecord, open: boolean): string {
  const tone = VALID_TONES.has(record.pillTone) ? record.pillTone : 'amber';
  const id = escapeHtml(record.id);
  const mcpRows = (record.mcp ?? []).map(renderMcpRow).join('');
  return `
    <article class="qt-panel qt-exec-card" data-tags="${escapeHtml((record.tags ?? []).join(','))}">
      <div style="display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 8px;">
        <div style="display: flex; flex-wrap: wrap; align-items: center; gap: 10px;">
          <span class="qt-mono text-muted" style="font-size: 12px;">${escapeHtml(record.time)}</span>
          <span class="qt-well qt-mono text-cyan" style="font-size: 12px; padding: 2px 8px;">${escapeHtml(record.lane)}</span>
          <span class="qt-mono text-fg" style="font-size: 14px; font-weight: 700;">${escapeHtml(record.sym)}</span>
          <span class="qt-pill" style="background: var(--qt-${tone}-soft); color: var(--qt-${tone});">${escapeHtml(record.pillText)}</span>
        </div>
        <span class="qt-mono text-muted" style="font-size: 12px;">${escapeHtml(record.stats)}</span>
      </div>
      <div class="qt-pipeline-grid">
        <div class="qt-well qt-pipe-node" style="border-left: 3px solid var(--qt-cyan);"><div class="qt-mono text-cyan" style="margin-bottom: 3px;">RUN</div><div class="text-fg" style="font-weight: 500;">${escapeHtml(record.n1)}</div></div>
        <div class="qt-well qt-pipe-node" style="border-left: 3px solid var(--qt-amber);"><div class="qt-mono text-amber" style="margin-bottom: 3px;">ACCEPTED SUBMISSIONS</div><div class="qt-mono text-fg" style="font-weight: 500;">${escapeHtml(record.n2)}</div></div>
        <div class="qt-well qt-pipe-node" style="border-left: 3px solid var(--qt-crimson);"><div class="qt-mono text-crimson" style="margin-bottom: 3px;">RECORDED ERRORS</div><div class="text-fg" style="font-weight: 500;">${escapeHtml(record.n3)}</div></div>
        <div class="qt-well qt-pipe-node" style="border-left: 3px solid var(--qt-emerald);"><div class="qt-mono text-emerald" style="margin-bottom: 3px;">ORDER LINKAGE</div><div class="qt-mono text-fg" style="font-weight: 500;">${escapeHtml(record.n4)}</div></div>
      </div>
      <div style="display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px; font-size: 12px;">
        <p class="text-muted" style="max-width: 78ch;">${escapeHtml(record.thesis)}</p>
        <button type="button" data-mcp-toggle="${id}" aria-expanded="${String(open)}" class="qt-well qt-mono text-cyan" style="padding: 4px 10px; font-size: 12px; font-weight: 700; cursor: pointer;">
          ${open ? 'HIDE MCP TELEMETRY ▴' : 'MCP TELEMETRY ▾'}
        </button>
      </div>
      <div id="mcp-${id}" class="qt-well qt-mcp-drawer" ${open ? '' : 'hidden'}>
        <div class="qt-mono" style="display: flex; flex-wrap: wrap; justify-content: space-between; gap: 8px; font-size: 12px;">
          <span class="text-fg" style="font-weight: 700;">MEDIATED DROVER MCP CALL LATENCY</span>
          <span class="text-muted">${record.mcp.length ? `${record.mcp.length} recorded calls` : 'No per-call telemetry recorded'}</span>
        </div>
        <div style="display: flex; flex-direction: column; gap: 8px;">${mcpRows}</div>
      </div>
    </article>`;
}

/** Count execution records across filter buckets. */
export function computeExecutionCounts(
  records: readonly ExecutionRecord[],
): ExecutionCounts {
  return {
    all: records.length,
    target_exit: records.filter((d) => d.tags?.includes('target_exit')).length,
    keep: records.filter((d) => d.tags?.includes('keep')).length,
    clamped_blocked: records.filter((d) => d.tags?.includes('clamped_blocked'))
      .length,
  };
}

/** Render escaped execution cards into the list container. */
export function renderExecutionCards(
  container: HTMLElement,
  records: readonly ExecutionRecord[],
): void {
  const expanded = new Set(
    Array.from(container.querySelectorAll<HTMLButtonElement>('[data-mcp-toggle][aria-expanded="true"]'))
      .map((button) => button.dataset.mcpToggle),
  );
  container.innerHTML = records.map((record) => renderCard(record, expanded.has(record.id))).join('');
}
