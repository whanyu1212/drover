/** Expandable Decision Ledger helpers, filtering, and HTML rendering for Activity. */

import type { ExecutionPlanDiff, ExecutionRecord, McpCallTrace } from '../data/terminalData';
import { escapeHtml } from './htmlEscape.ts';

export type ExecutionFilter = 'all' | 'target_exit' | 'clamped_blocked' | 'keep' | 'l0_screen';

export interface ExecutionCounts {
  all: number;
  target_exit: number;
  clamped_blocked: number;
  keep: number;
  l0_screen: number;
  noop: number;
}

export interface ExecutionFilterState {
  filter: ExecutionFilter;
  symbol: string;
  hideNoop: boolean;
}

export interface RenderLedgerOptions {
  expandedIds: ReadonlySet<string>;
  expandedMcpIds: ReadonlySet<string>;
}

const VALID_TONES = new Set(['emerald', 'amber', 'crimson']);

export function isNoopRecord(record: ExecutionRecord): boolean {
  return Boolean(record.isNoop || record.tags?.includes('noop'));
}

function splitSymbolTokens(sym: string): string[] {
  return sym
    .split(',')
    .map((part) => part.trim())
    .filter((part) => Boolean(part) && part !== '…' && part !== '...');
}

/** Count execution records across Activity filter buckets. */
export function computeExecutionCounts(
  records: readonly ExecutionRecord[],
  hideNoop = true,
): ExecutionCounts {
  const noop = records.filter(isNoopRecord).length;
  const visible = hideNoop ? records.filter((r) => !isNoopRecord(r)) : records;
  return {
    all: visible.length,
    target_exit: visible.filter((d) => d.tags?.includes('target_exit')).length,
    clamped_blocked: visible.filter((d) => d.tags?.includes('clamped_blocked')).length,
    keep: visible.filter((d) => d.tags?.includes('keep')).length,
    l0_screen: visible.filter((d) => d.tags?.includes('l0_screen')).length,
    noop,
  };
}

/** Extract sorted unique ticker tokens from execution records for the symbol filter. */
export function extractSymbols(records: readonly ExecutionRecord[]): string[] {
  const set = new Set<string>();
  for (const record of records) {
    for (const token of splitSymbolTokens(record.sym)) {
      set.add(token);
    }
  }
  return Array.from(set).sort((a, b) => a.localeCompare(b));
}

/** Filter execution records by bucket tag, symbol token, and hide-noop setting. */
export function filterExecutions(
  records: readonly ExecutionRecord[],
  state: ExecutionFilterState,
): ExecutionRecord[] {
  return records.filter((record) => {
    if (state.hideNoop && isNoopRecord(record)) return false;
    if (state.filter !== 'all' && !record.tags?.includes(state.filter)) return false;
    if (state.symbol && !splitSymbolTokens(record.sym).includes(state.symbol)) return false;
    return true;
  });
}

/** Pick the first material (non-noop) record id to auto-expand on initial view. */
export function pickDefaultExpandedId(records: readonly ExecutionRecord[]): string | null {
  return (records.find((r) => !isNoopRecord(r)) ?? records[0])?.id ?? null;
}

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

function fmtPct(v: number | null): string {
  return v === null ? '—' : `${v.toFixed(1)}%`;
}

function fmtPrice(v: number | null): string {
  return v === null ? '—' : `$${v.toFixed(2)}`;
}

function renderPlanDiff(diff: ExecutionPlanDiff): string {
  const stanceText = diff.prevStance
    ? `${escapeHtml(diff.prevStance)} → ${escapeHtml(diff.stance)}`
    : escapeHtml(diff.stance);
  const weightText =
    diff.requestedWeight !== null &&
    diff.approvedWeight !== null &&
    Math.abs(diff.requestedWeight - diff.approvedWeight) > 0.05
      ? `${fmtPct(diff.prevWeight)} → ${fmtPct(diff.requestedWeight)} req → ${fmtPct(diff.approvedWeight)} approved`
      : `${fmtPct(diff.prevWeight)} → ${fmtPct(diff.approvedWeight)}`;
  const stopText = diff.prevStop !== null ? `${fmtPrice(diff.prevStop)} → ${fmtPrice(diff.stop)}` : fmtPrice(diff.stop);
  const adjHtml = diff.adjustments.length
    ? `<div class="qt-plan-adj">${diff.adjustments.map((a) => `<span class="qt-pill qt-adj-pill">${escapeHtml(a)}</span>`).join('')}</div>`
    : '';
  return `
    <div class="qt-well qt-plan-diff-item">
      <div class="qt-plan-diff-top">
        <span class="qt-mono text-fg" style="font-weight: 700;">${escapeHtml(diff.symbol)} · plan-${diff.planId}</span>
        <span class="qt-mono text-cyan">${stanceText}</span>
        <span class="qt-mono text-fg">Wt: ${escapeHtml(weightText)}</span>
        <span class="qt-mono text-muted">Stop: ${escapeHtml(stopText)}</span>
        ${diff.tp !== null ? `<span class="qt-mono text-muted">TP: ${escapeHtml(fmtPrice(diff.tp))}</span>` : ''}
      </div>
      ${adjHtml}
    </div>`;
}

function renderLedgerRow(
  record: ExecutionRecord,
  open: boolean,
  mcpOpen: boolean,
): string {
  const tone = VALID_TONES.has(record.pillTone) ? record.pillTone : 'amber';
  const id = escapeHtml(record.id);
  const headline = record.headline || record.n4 || record.n2;
  const mcpList = record.mcp ?? [];
  const mcpRows = mcpList.map(renderMcpRow).join('');
  const diffsHtml = record.planDiffs?.length
    ? `<div class="qt-plan-diffs">${record.planDiffs.map(renderPlanDiff).join('')}</div>`
    : '';
  const invHtml = record.invalidation
    ? `<div class="qt-thesis-inv"><span class="qt-mono text-crimson" style="font-weight: 700;">Invalidation · </span><span class="text-muted">${escapeHtml(record.invalidation)}</span></div>`
    : '';
  const modelTag = record.model
    ? `<span class="qt-mono text-muted" style="font-size: 11px;">model: ${escapeHtml(record.model)}</span>`
    : '';

  return `
    <article class="qt-panel qt-ledger-row" data-id="${id}" data-open="${String(open)}">
      <button
        type="button"
        class="qt-ledger-summary"
        data-row-toggle="${id}"
        aria-expanded="${String(open)}"
        aria-controls="detail-${id}"
      >
        <span class="qt-ledger-chevron qt-mono" aria-hidden="true">${open ? '▾' : '▸'}</span>
        <span class="qt-mono qt-ledger-time">${escapeHtml(record.time)}</span>
        <span class="qt-well qt-mono qt-ledger-lane" data-lane="${escapeHtml(record.lane)}">${escapeHtml(record.lane)}</span>
        <span class="qt-mono qt-ledger-sym">${escapeHtml(record.sym || 'PORTFOLIO')}</span>
        <span class="qt-pill qt-ledger-pill" style="background: var(--qt-${tone}-soft); color: var(--qt-${tone});">${escapeHtml(record.pillText)}</span>
        <span class="qt-ledger-headline">${escapeHtml(headline)}</span>
        <span class="qt-mono qt-ledger-stats">${escapeHtml(record.stats)}</span>
      </button>

      <div id="detail-${id}" class="qt-ledger-body" ${open ? '' : 'hidden'}>
        <div class="qt-pipeline-grid">
          <div class="qt-well qt-pipe-node" style="border-left: 3px solid var(--qt-cyan);">
            <div class="qt-mono text-cyan" style="margin-bottom: 3px;">01 TRIGGER</div>
            <div class="text-fg" style="font-weight: 500;">${escapeHtml(record.n1)}</div>
          </div>
          <div class="qt-well qt-pipe-node" style="border-left: 3px solid var(--qt-amber);">
            <div class="qt-mono text-amber" style="margin-bottom: 3px;">02 AGENT PLAN</div>
            <div class="qt-mono text-fg" style="font-weight: 500;">${escapeHtml(record.n2)}</div>
          </div>
          <div class="qt-well qt-pipe-node" style="border-left: 3px solid var(--qt-crimson);">
            <div class="qt-mono text-crimson" style="margin-bottom: 3px;">03 RISK ENGINE</div>
            <div class="text-fg" style="font-weight: 500;">${escapeHtml(record.n3)}</div>
          </div>
          <div class="qt-well qt-pipe-node" style="border-left: 3px solid var(--qt-emerald);">
            <div class="qt-mono text-emerald" style="margin-bottom: 3px;">04 LANE 0 EXEC</div>
            <div class="qt-mono text-fg" style="font-weight: 500;">${escapeHtml(record.n4)}</div>
          </div>
        </div>
        ${diffsHtml}
        <div class="qt-well qt-thesis-block">
          <div><span class="qt-mono text-cyan" style="font-weight: 700;">Thesis · </span><span class="text-fg">${escapeHtml(record.thesis)}</span></div>
          ${invHtml}
        </div>
        <div class="qt-ledger-meta-row">
          <div style="display: flex; align-items: center; gap: 10px; flex-wrap: wrap;">
            ${modelTag}
          </div>
          <button
            type="button"
            data-mcp-toggle="${id}"
            aria-expanded="${String(mcpOpen)}"
            aria-controls="mcp-${id}"
            class="qt-well qt-mono text-cyan qt-mcp-btn"
          >
            ${mcpOpen ? `HIDE MCP TRACE (${mcpList.length}) ▴` : `MCP TRACE (${mcpList.length}) ▾`}
          </button>
        </div>
        <div id="mcp-${id}" class="qt-well qt-mcp-drawer" ${mcpOpen ? '' : 'hidden'}>
          <div class="qt-mono" style="display: flex; flex-wrap: wrap; justify-content: space-between; gap: 8px; font-size: 12px;">
            <span class="text-fg" style="font-weight: 700;">MEDIATED DROVER MCP CALL LATENCY</span>
            <span class="text-emerald">${mcpList.length ? `${mcpList.length} calls · 0 broker tokens` : '0 MCP calls recorded'}</span>
          </div>
          <div style="display: flex; flex-direction: column; gap: 8px;">${mcpRows}</div>
        </div>
      </div>
    </article>`;
}

/** Render escaped expandable ledger rows into HTML string. */
export function renderLedgerHtml(
  records: readonly ExecutionRecord[],
  options: RenderLedgerOptions,
): string {
  return records
    .map((record) =>
      renderLedgerRow(
        record,
        options.expandedIds.has(record.id),
        options.expandedMcpIds.has(record.id),
      ),
    )
    .join('');
}

const LAST_HTML = new WeakMap<HTMLElement, string>();

/** Synchronize the render cache after a local DOM toggle so unchanged SSE ticks skip rewrites. */
export function syncLedgerCache(
  container: HTMLElement,
  records: readonly ExecutionRecord[],
  options: RenderLedgerOptions,
): void {
  LAST_HTML.set(container, renderLedgerHtml(records, options));
}

function captureFocusedToggle(container: HTMLElement): { attr: 'rowToggle' | 'mcpToggle'; id: string } | null {
  const active = container.ownerDocument?.activeElement as HTMLElement | null;
  if (!active || !container.contains(active)) return null;
  if (active.dataset.rowToggle) return { attr: 'rowToggle', id: active.dataset.rowToggle };
  if (active.dataset.mcpToggle) return { attr: 'mcpToggle', id: active.dataset.mcpToggle };
  return null;
}

function restoreFocusedToggle(
  container: HTMLElement,
  target: { attr: 'rowToggle' | 'mcpToggle'; id: string } | null,
): void {
  if (!target) return;
  const selector = target.attr === 'rowToggle' ? '[data-row-toggle]' : '[data-mcp-toggle]';
  const match = Array.from(container.querySelectorAll<HTMLButtonElement>(selector)).find(
    (btn) => btn.dataset[target.attr] === target.id,
  );
  match?.focus({ preventScroll: true });
}

/** Render escaped ledger rows into the list container when content changes, preserving focus/state. */
export function renderExecutionCards(
  container: HTMLElement,
  records: readonly ExecutionRecord[],
  options?: RenderLedgerOptions,
): void {
  const expandedIds =
    options?.expandedIds ??
    new Set(
      Array.from(container.querySelectorAll<HTMLButtonElement>('[data-row-toggle][aria-expanded="true"]'))
        .map((button) => button.dataset.rowToggle)
        .filter((id): id is string => Boolean(id)),
    );
  const expandedMcpIds =
    options?.expandedMcpIds ??
    new Set(
      Array.from(container.querySelectorAll<HTMLButtonElement>('[data-mcp-toggle][aria-expanded="true"]'))
        .map((button) => button.dataset.mcpToggle)
        .filter((id): id is string => Boolean(id)),
    );
  const nextHtml = renderLedgerHtml(records, { expandedIds, expandedMcpIds });
  if (LAST_HTML.get(container) === nextHtml && container.children.length === records.length) {
    return;
  }
  const focused = captureFocusedToggle(container);
  LAST_HTML.set(container, nextHtml);
  container.innerHTML = nextHtml;
  restoreFocusedToggle(container, focused);
}
