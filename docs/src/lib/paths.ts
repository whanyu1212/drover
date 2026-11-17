/** Helpers for GitHub Pages subpath-safe URL construction. */

/** Prefix an internal docs path with Astro's configured BASE_URL (e.g. /drover/). */
export function withBase(path = ''): string {
  const rawBase = import.meta.env.BASE_URL || '/';
  const base = rawBase.endsWith('/') ? rawBase : `${rawBase}/`;
  const clean = path.replace(/^\/+/, '');
  return `${base}${clean}`;
}
