/** Interactive equity vs. SPY + gross exposure chart controller. */

import { CHART_SERIES, type ChartSeries } from '../data/terminalData';
import { escapeHtml } from './htmlEscape';
import { formatEquityAxisLabel, projectEquitySeries, type ProjectedPoint } from './svgGeometry';

export interface EquityChartHandle {
  updateSeries: (series5d: ChartSeries | null, series1d: ChartSeries | null) => void;
}

function setAttr(id: string, attr: string, value: string): void {
  document.getElementById(id)?.setAttribute(attr, value);
}

function fmtMoney(v: number): string {
  return '$' + Math.round(v).toLocaleString('en-US');
}

function formatReadout(pt: ProjectedPoint, benchmarkAvailable = true): string {
  const alphaBps = Math.round((pt.eqRet - (pt.spyRet ?? 0)) * 100);
  const eqSign = pt.eqRet >= 0 ? '+' : '−';
  const spySign = (pt.spyRet ?? 0) >= 0 ? '+' : '−';
  const aSign = alphaBps >= 0 ? '+' : '−';
  const eqColor = pt.eqRet >= 0 ? 'var(--qt-emerald)' : 'var(--qt-crimson)';
  const fillPill = pt.fill
    ? `<span class="qt-well" style="padding: 1px 6px; color: var(--qt-fg);">${escapeHtml(pt.fill.label)}</span>`
    : '';
  return [
    `<span>${escapeHtml(pt.t)}</span>`,
    `<span class="text-fg" style="font-weight: 700;">${fmtMoney(pt.eq)}</span>`,
    `<span style="color: ${eqColor};">Drover ${eqSign}${Math.abs(pt.eqRet).toFixed(2)}%</span>`,
    benchmarkAvailable && pt.spyRet !== null ? `<span>SPY ${spySign}${Math.abs(pt.spyRet).toFixed(2)}%</span>` : '<span>Benchmark unavailable</span>',
    benchmarkAvailable && pt.spyRet !== null ? `<span class="ws-readout-alpha">Alpha ${aSign}${Math.abs(alphaBps)} bps</span>` : '',
    `<span>Exposure ${pt.exp === null ? '—' : pt.exp.toFixed(1)}%</span>`,
    fillPill,
  ].join('');
}

function buildGridSvg(labels: readonly number[], yMin: number, yMax: number): string {
  const y0 = 10;
  const y1 = 186;
  const span = yMax - yMin || 1;
  return labels
    .map((val) => {
      const y = y1 - ((val - yMin) / span) * (y1 - y0);
      const lbl = formatEquityAxisLabel(val);
      return `<line x1="56" y1="${y.toFixed(1)}" x2="746" y2="${y.toFixed(1)}" stroke="var(--qt-border)" stroke-width="1"></line>
              <text x="52" text-anchor="end" y="${(y + 4).toFixed(1)}" fill="var(--qt-muted)" font-size="9" class="qt-mono">${lbl}</text>`;
    })
    .join('');
}

function buildExposureGridSvg(): string {
  const expTop = 213;
  const expBot = 263;
  const expMax = 65;
  return [30, 60]
    .map((pct) => {
      const y = expBot - (pct / expMax) * (expBot - expTop);
      return `<line x1="56" y1="${y.toFixed(1)}" x2="746" y2="${y.toFixed(1)}" stroke="var(--qt-border)" stroke-width="1" stroke-dasharray="2 3"></line>
              <text x="12" y="${(y + 4).toFixed(1)}" fill="var(--qt-muted)" font-size="12" class="qt-mono">${pct}%</text>`;
    })
    .join('');
}

function renderFillMarkers(pts: readonly ProjectedPoint[]): void {
  const markersEl = document.getElementById('qt-eq-markers');
  if (!markersEl) return;
  markersEl.innerHTML = pts
    .filter((p) => p.fill != null)
    .map((p) => {
      const label = escapeHtml(p.fill ? p.fill.label : '');
      const clr = p.fill && p.fill.kind === 'up' ? 'var(--qt-emerald)' : 'var(--qt-crimson)';
      return `<circle cx="${p.x.toFixed(1)}" cy="${p.yEq.toFixed(1)}" r="4.5" fill="${clr}" stroke="var(--qt-panel)" stroke-width="1.5">
                <title>${escapeHtml(p.t)} · ${label}</title>
              </circle>`;
    })
    .join('');
}

function renderXAxisTicks(pts: readonly ProjectedPoint[], xTicks: ChartSeries['xTicks']): void {
  const xAxisEl = document.getElementById('qt-xaxis');
  if (!xAxisEl) return;
  xAxisEl.innerHTML = xTicks
    .filter((tk) => tk.idx >= 0 && tk.idx < pts.length)
    .map((tk, idx, arr) => {
      const pt = pts[tk.idx];
      const anchor = idx === 0 ? 'start' : idx === arr.length - 1 ? 'end' : 'middle';
      return `<text x="${pt.x.toFixed(1)}" y="282" text-anchor="${anchor}" fill="var(--qt-muted)" font-size="12" class="qt-mono">${escapeHtml(tk.label)}</text>`;
    })
    .join('');
}

function updateChartPaths(pts: readonly ProjectedPoint[], xTicks: ChartSeries['xTicks']): void {
  const y1 = 186;
  const expBot = 263;
  const eqPath = pts.map((p, i) => `${i === 0 ? 'M' : 'L'} ${p.x.toFixed(1)} ${p.yEq.toFixed(1)}`).join(' ');
  const eqArea = `${eqPath} L ${pts[pts.length - 1].x.toFixed(1)} ${y1} L ${pts[0].x.toFixed(1)} ${y1} Z`;
  const spyPath = pts.map((p, i) => `${i === 0 ? 'M' : 'L'} ${p.x.toFixed(1)} ${p.ySpy.toFixed(1)}`).join(' ');
  const expPath = pts.map((p, i) => `${i === 0 ? 'M' : 'L'} ${p.x.toFixed(1)} ${p.yExp.toFixed(1)}`).join(' ');
  const expArea = `${expPath} L ${pts[pts.length - 1].x.toFixed(1)} ${expBot} L ${pts[0].x.toFixed(1)} ${expBot} Z`;

  setAttr('qt-eq-line', 'd', eqPath);
  setAttr('qt-eq-area', 'd', eqArea);
  setAttr('qt-spy-line', 'd', spyPath);
  setAttr('qt-exp-line', 'd', expPath);
  setAttr('qt-exp-area', 'd', expArea);
  setAttr('qt-exp-hatch-area', 'd', expArea);
  const lastPt = pts[pts.length - 1];
  if (lastPt) {
    const xStr = lastPt.x.toFixed(1);
    const yStr = lastPt.yEq.toFixed(1);
    setAttr('qt-eq-tip-ring', 'cx', xStr);
    setAttr('qt-eq-tip-ring', 'cy', yStr);
    setAttr('qt-eq-tip-dot', 'cx', xStr);
    setAttr('qt-eq-tip-dot', 'cy', yStr);
    setAttr('qt-eq-tip', 'visibility', 'visible');
  } else {
    setAttr('qt-eq-tip', 'visibility', 'hidden');
  }
  renderFillMarkers(pts);
  renderXAxisTicks(pts, xTicks);
}

function styleRangeButtons(activeRange: '5D' | '1D'): void {
  document.querySelectorAll<HTMLButtonElement>('[data-range]').forEach((btn) => {
    const active = btn.dataset.range === activeRange;
    btn.style.background = active ? 'var(--qt-panel)' : 'transparent';
    btn.style.color = active ? 'var(--qt-accent)' : 'var(--qt-muted)';
    btn.style.borderColor = active ? 'var(--qt-border-bright)' : 'transparent';
    btn.setAttribute('aria-pressed', String(active));
  });
}

function findNearestPoint(pts: readonly ProjectedPoint[], svgX: number): ProjectedPoint {
  return pts.reduce((best, pt) => (Math.abs(pt.x - svgX) < Math.abs(best.x - svgX) ? pt : best));
}

function updateCrosshair(pt: ProjectedPoint): void {
  const xStr = pt.x.toFixed(1);
  setAttr('qt-hline', 'x1', xStr);
  setAttr('qt-hline', 'x2', xStr);
  setAttr('qt-heq', 'cx', xStr);
  setAttr('qt-heq', 'cy', pt.yEq.toFixed(1));
  setAttr('qt-hspy', 'cx', xStr);
  setAttr('qt-hspy', 'cy', pt.ySpy.toFixed(1));
  setAttr('qt-hexp', 'cx', xStr);
  setAttr('qt-hexp', 'cy', pt.yExp.toFixed(1));
}

/** Attach range buttons and hover crosshair behavior to the cockpit chart SVG. */
export function mountEquityChart(): EquityChartHandle {
  const svg = document.getElementById('qt-svg') as SVGSVGElement | null;
  const hit = document.getElementById('qt-hit');
  const hoverGroup = document.getElementById('qt-hover');
  const readout = document.getElementById('hud-chart-readout');
  const eqGrid = document.getElementById('qt-eq-grid');
  const expGrid = document.getElementById('qt-exp-grid');
  if (!svg || !hit || !hoverGroup || !readout || !eqGrid || !expGrid) {
    return { updateSeries: () => {} };
  }

  let seriesMap: Record<'5D' | '1D', ChartSeries | null> = {
    '5D': CHART_SERIES['5D'],
    '1D': CHART_SERIES['1D'],
  };
  let activeRange: '5D' | '1D' = '5D';
  let projected: ProjectedPoint[] = [];

  const renderRange = (range: '5D' | '1D') => {
    activeRange = range;
    styleRangeButtons(range);
    const cfg = seriesMap[range];
    hoverGroup.setAttribute('opacity', '0');
    const benchmarkText = document.getElementById('benchmark-legend-text') ?? document.getElementById('benchmark-legend');
    if (benchmarkText) benchmarkText.textContent = cfg && cfg.benchmarkAvailable !== false ? 'SPY · normalized' : 'Benchmark unavailable';
    if (!cfg || cfg.points.length === 0) {
      projected = [];
      for (const id of ['qt-eq-line', 'qt-eq-area', 'qt-spy-line', 'qt-exp-line', 'qt-exp-area', 'qt-exp-hatch-area']) setAttr(id, 'd', '');
      setAttr('qt-eq-tip', 'visibility', 'hidden');
      for (const id of ['qt-eq-grid', 'qt-exp-grid', 'qt-eq-markers', 'qt-xaxis']) { const el = document.getElementById(id); if (el) el.innerHTML = ''; }
      readout.textContent = 'No equity history available';
      return;
    }
    projected = projectEquitySeries(cfg);
    eqGrid.innerHTML = buildGridSvg(cfg.yLabels, cfg.yMin, cfg.yMax);
    expGrid.innerHTML = buildExposureGridSvg();
    updateChartPaths(projected, cfg.xTicks);
    if (cfg.benchmarkAvailable === false || cfg.points.some((point) => point.spyRet === null)) setAttr('qt-spy-line', 'd', '');
    if (cfg.points.some((point) => point.exp === null)) { setAttr('qt-exp-line', 'd', ''); setAttr('qt-exp-area', 'd', ''); setAttr('qt-exp-hatch-area', 'd', ''); }
    setAttr('qt-hspy', 'visibility', cfg.benchmarkAvailable === false || cfg.points.some((point) => point.spyRet === null) ? 'hidden' : 'visible');
    setAttr('qt-hexp', 'visibility', cfg.points.some((point) => point.exp === null) ? 'hidden' : 'visible');
    if (projected.length > 0) readout.innerHTML = formatReadout(projected[projected.length - 1], seriesMap[activeRange]?.benchmarkAvailable !== false);
  };

  hit.addEventListener('mousemove', (e) => {
    if (projected.length === 0) return;
    const rect = svg.getBoundingClientRect();
    const nearest = findNearestPoint(projected, ((e.clientX - rect.left) / rect.width) * 760);
    hoverGroup.setAttribute('opacity', '1');
    updateCrosshair(nearest);
    readout.innerHTML = formatReadout(nearest, seriesMap[activeRange]?.benchmarkAvailable !== false);
  });

  hit.addEventListener('mouseleave', () => {
    hoverGroup.setAttribute('opacity', '0');
    if (projected.length > 0) readout.innerHTML = formatReadout(projected[projected.length - 1], seriesMap[activeRange]?.benchmarkAvailable !== false);
  });

  document.querySelectorAll<HTMLButtonElement>('[data-range]').forEach((btn) => {
    btn.addEventListener('click', () => renderRange(btn.dataset.range === '1D' ? '1D' : '5D'));
  });

  renderRange('5D');
  return {
    updateSeries: (series5d, series1d) => {
      seriesMap = {
        '5D': series5d,
        '1D': series1d,
      };
      renderRange(activeRange);
    },
  };
}
