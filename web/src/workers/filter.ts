// Latest sample per location inside a filter. Pure core + worker wiring at the bottom.
export interface SampleColumns { location: Uint32Array; day: Int32Array; matrix: Uint8Array; value: Float32Array; predicted: Float32Array }
export interface FilterMsg { matrices: number[]; yearFrom: number; yearTo: number; colourMode: 'measured' | 'predicted' | 'error' }
export interface FilterResult {
  /** 1 where the location has a sample in the filter */
  has: Uint8Array;
  /** day of the latest sample in the filter */
  latest: Int32Array;
  /** measured value of that sample */
  value: Float32Array;
  /** matrix code of that sample */
  matrix: Uint8Array;
  /** value for the colour mode (NaN when unavailable) */
  colour: Float32Array;
}

const yearStart = (y: number) => Date.UTC(y, 0, 1) / 86400000;

/** Samples are sorted by (location, day), so the last match per location is the latest. */
export function latestPerLocation(s: SampleColumns, nLocations: number, f: FilterMsg): FilterResult {
  const has = new Uint8Array(nLocations);
  const latest = new Int32Array(nLocations);
  const value = new Float32Array(nLocations).fill(NaN);
  const matrix = new Uint8Array(nLocations);
  const colour = new Float32Array(nLocations).fill(NaN);
  const set = new Uint8Array(256);
  for (const m of f.matrices) set[m] = 1;
  const d0 = yearStart(f.yearFrom), d1 = yearStart(f.yearTo + 1);
  for (let i = 0; i < s.location.length; i++) {
    const d = s.day[i]!;
    if (d < d0 || d >= d1 || !set[s.matrix[i]!]) continue;
    const l = s.location[i]!;
    if (has[l] && d < latest[l]!) continue;
    has[l] = 1; latest[l] = d;
    const v = s.value[i]!, p = s.predicted[i]!;
    value[l] = v; matrix[l] = s.matrix[i]!;
    colour[l] = f.colourMode === 'measured' ? v : f.colourMode === 'predicted' ? p : Math.log1p(v) - Math.log1p(p);
  }
  return { has, latest, value, matrix, colour };
}

// Worker wiring: first message carries the columns + location count, later ones are filters.
const G = globalThis as unknown as { WorkerGlobalScope?: new () => unknown };
if (G.WorkerGlobalScope && self instanceof (G.WorkerGlobalScope as never)) {
  let cols: SampleColumns | undefined, n = 0;
  self.onmessage = (e: MessageEvent<{ init?: { cols: SampleColumns; n: number }; filter?: FilterMsg; id?: number }>) => {
    if (e.data.init) { cols = e.data.init.cols; n = e.data.init.n; return; }
    if (!cols || !e.data.filter) return;
    const r = latestPerLocation(cols, n, e.data.filter);
    (self as unknown as Worker).postMessage({ id: e.data.id, ...r }, [r.has.buffer, r.latest.buffer, r.value.buffer, r.matrix.buffer, r.colour.buffer]);
  };
}
