// Latest sample per location inside a filter. Pure core + worker wiring at the bottom.
export interface SampleColumns { location: Uint32Array; day: Int32Array; matrix: Uint8Array; value: Float32Array; predicted: Float32Array; absent: Uint8Array }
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
  /** bit s set when the location has a sample of training split s in the filter (0 train, 1 validation, 2 test); #dev only */
  splits: Uint8Array;
}

const yearStart = (y: number) => Date.UTC(y, 0, 1) / 86400000;

/** Samples are sorted by (location, day), so the last match per location is the latest. `split` is per sample, as `samples`. */
export function latestPerLocation(s: SampleColumns, nLocations: number, f: FilterMsg, split?: Uint8Array): FilterResult {
  const has = new Uint8Array(nLocations);
  const latest = new Int32Array(nLocations);
  const value = new Float32Array(nLocations).fill(NaN);
  const matrix = new Uint8Array(nLocations);
  const colour = new Float32Array(nLocations).fill(NaN);
  const splits = new Uint8Array(nLocations);
  const set = new Uint8Array(256);
  for (const m of f.matrices) set[m] = 1;
  const d0 = yearStart(f.yearFrom), d1 = yearStart(f.yearTo + 1);
  for (let i = 0; i < s.location.length; i++) {
    const d = s.day[i]!;
    if (d < d0 || d >= d1 || !set[s.matrix[i]!]) continue;
    const l = s.location[i]!;
    if (split) splits[l]! |= 1 << split[i]!; // every sample in the filter, not only the latest
    if (has[l] && d < latest[l]!) continue;
    has[l] = 1; latest[l] = d;
    const v = s.value[i]!, p = s.predicted[i]!;
    value[l] = v; matrix[l] = s.matrix[i]!;
    colour[l] = f.colourMode === 'measured' ? v : f.colourMode === 'predicted' ? (s.absent[i] ? 0 : p) : Math.log1p(v) - Math.log1p(p);
  }
  return { has, latest, value, matrix, colour, splits };
}

// Worker wiring: first message carries the columns + location count, later ones are filters or the #dev split column.
const G = globalThis as unknown as { WorkerGlobalScope?: new () => unknown };
if (G.WorkerGlobalScope && self instanceof (G.WorkerGlobalScope as never)) {
  let cols: SampleColumns | undefined, n = 0, split: Uint8Array | undefined, last: FilterMsg | undefined;
  self.onmessage = (e: MessageEvent<{ init?: { cols: SampleColumns; n: number }; filter?: FilterMsg; split?: Uint8Array; id?: number }>) => {
    if (e.data.init) { cols = e.data.init.cols; n = e.data.init.n; return; }
    if (e.data.split) split = e.data.split; // arrives after the first filter: answer that filter again with the splits
    last = e.data.filter ?? last;
    if (!cols || !last) return;
    const r = latestPerLocation(cols, n, last, split);
    (self as unknown as Worker).postMessage({ id: e.data.id, ...r }, [r.has.buffer, r.latest.buffer, r.value.buffer, r.matrix.buffer, r.colour.buffer, r.splits.buffer]);
  };
}
