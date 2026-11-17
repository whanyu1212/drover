import type { SymbolPlanItem } from '../data/terminalData';

/** Keep recorded prices visible when optional levels cannot form a complete ruler. */
export function formatAvailablePriceLevels(
  plan: Pick<SymbolPlanItem, 'stop' | 'last' | 'watch' | 'tp' | 'band'>,
): string {
  const labels: string[] = [];
  if (plan.stop !== null) labels.push(`Stop $${plan.stop.toFixed(2)}`);
  if (plan.band !== null) labels.push(`Limit $${plan.band[0].toFixed(2)}–$${plan.band[1].toFixed(2)}`);
  if (plan.watch !== null) labels.push(`Watch $${plan.watch.toFixed(2)}`);
  if (plan.tp !== null) labels.push(`Take profit $${plan.tp.toFixed(2)}`);
  if (plan.last !== null) labels.push(`Last $${plan.last.toFixed(2)}`);
  return labels.join(' · ') || 'Price levels unavailable';
}
