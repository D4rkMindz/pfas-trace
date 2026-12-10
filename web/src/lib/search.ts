/** Commune rows from /geo/communes.json: [name, lon, lat, département]. */
export type Commune = [string, number, number, string];

/** Lowercase, drop accents, treat apostrophes and hyphens as spaces. */
export const fold = (s: string) => s.normalize('NFD').replace(/\p{M}/gu, '').toLowerCase().replace(/['’\-]/g, ' ').replace(/\s+/g, ' ').trim();

/** Prefix matches on the folded name, alphabetical (folded, then exact) so ties are stable. */
export function searchCommunes(list: Commune[], query: string, limit = 8): Commune[] {
  const q = fold(query);
  if (!q) return [];
  const hits: [string, Commune][] = [];
  for (const c of list) {
    const f = fold(c[0]);
    if (f.startsWith(q)) hits.push([f, c]);
  }
  hits.sort((a, b) => (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : a[1][0].localeCompare(b[1][0]) || a[1][3].localeCompare(b[1][3])));
  return hits.slice(0, limit).map((h) => h[1]);
}
