import type { Story } from './story';
import { t } from './i18n.svelte';
import { DataType, tableFromIPC, type Table } from 'apache-arrow';

export interface Health { status: 'ok' | 'starting'; versions: Record<string, unknown> }
// Shapes below follow §8.2/§8.3; only fields the UI reads are typed strictly.
export interface Meta {
  matrices: { code: number; name: string; unit: string; unit_group: 'water' | 'solid' }[];
  source_groups: { code: number; name: string; label: string }[];
  departements: { index: number; code: string; name: string; level?: 1 | 2 | 3 | 4 }[];
  thresholds: { water: [number, number]; solid: [number, number] };
  champion: { version: string; run_name: string; family: string; test_rmse: number; test_r2: number };
  [k: string]: unknown;
}
export interface Facility {
  facility_id: number; name: string; city: string; category: string; type: string; source_group: string; distance_km: number;
}
export interface Place {
  location_id: number; name: string; city: string; departement: { code: string; name: string };
  samples: { date: string; matrix: string; value: number; unit: string; level: number; predicted: number | null }[];
  nearest: Facility[];
}
export interface Prediction {
  level: number; value: number; low: number; high: number; unit: string; p_nonzero: number | null;
  nearest: Facility[]; attention: { facility_id: number; share: number }[] | null; model_version: string;
}
export type Columns = Record<string, ArrayLike<unknown>>;

/** `code` is the 422 body's error ("outside", "matrix", "year") when the server sent one. */
export class ApiError extends Error {
  constructor(url: string, readonly status: number, readonly code?: string) { super(`${url}: ${status}`); }
}

/** What the what-if card shows for a failed request; anything but a 422 is a network or server failure. */
export function predictFailure(e: unknown): { kind: 'outside' | 'bad' | 'failed'; message: string } {
  const code = e instanceof ApiError && e.status === 422 ? e.code : undefined;
  if (code === 'outside') return { kind: 'outside', message: t('fail.outside') };
  if (code === 'matrix' || code === 'year') return { kind: 'bad', message: t('fail.bad', { what: t(code === 'matrix' ? 'fail.matrix' : 'fail.year') }) };
  return { kind: 'failed', message: t('fail.failed', { detail: e instanceof ApiError ? t('fail.http', { status: e.status }) : t('fail.network') }) };
}

/** Rows for the card: level, value, 80% interval, detection probability (null hides the row). */
export function predictView(p: Prediction) {
  const names = new Map(p.nearest.map((f) => [f.facility_id, f.name]));
  return {
    level: p.level, value: p.value, low: p.low, high: p.high, unit: p.unit as 'ng/l' | 'ng/kg',
    detection: p.p_nonzero == null ? null : p.p_nonzero, version: p.model_version,
    nearest: p.nearest.slice(0, 5),
    attention: (p.attention ?? []).slice().sort((a, b) => b.share - a.share).slice(0, 5)
      .map((a) => ({ name: names.get(a.facility_id) ?? t('whatif.facility', { id: a.facility_id }), share: a.share })),
  };
}

// ETag cache keyed by URL: a 304 returns the previous result.
const cache = new Map<string, { etag: string; data: unknown }>();
const STARTING_RETRY_MS = 2000;

async function get<T>(url: string, signal: AbortSignal | undefined, parse: (r: Response) => Promise<T>): Promise<T> {
  const prev = cache.get(url);
  const res = await fetch(url, { signal, headers: prev ? { 'If-None-Match': prev.etag } : {} });
  if (res.status === 304 && prev) return prev.data as T;
  if (!res.ok) {
    const body = await res.json().catch(() => undefined);
    // The API answers 503 "starting" until its first snapshot is built: wait for it instead of failing the page.
    if (res.status === 503 && body?.status === 'starting') {
      await new Promise((ok, fail) => {
        const t = setTimeout(ok, STARTING_RETRY_MS);
        signal?.addEventListener('abort', () => { clearTimeout(t); fail(signal.reason); }, { once: true });
      });
      return get(url, signal, parse);
    }
    throw new ApiError(url, res.status, body?.error);
  }
  const data = await parse(res);
  const etag = res.headers.get('ETag');
  if (etag) cache.set(url, { etag, data });
  return data;
}

const json = <T>(url: string, signal?: AbortSignal) => get<T>(url, signal, (r) => r.json());

/** Numeric columns become typed arrays (zero copy where possible), others plain arrays. */
export function columns(table: Table): Columns {
  const out: Columns = {};
  for (const f of table.schema.fields) {
    const col = table.getChild(f.name)!;
    out[f.name] = DataType.isInt(f.type) || DataType.isFloat(f.type) ? (col.toArray() as ArrayLike<number>) : Array.from(col);
  }
  return out;
}

const arrow = (name: string, signal?: AbortSignal) =>
  get(`/api/data/${name}.arrow`, signal, async (r) => columns(tableFromIPC(await r.arrayBuffer())));

export const fetchHealth = (s?: AbortSignal) => json<Health>('/api/health', s);
export const fetchMeta = (s?: AbortSignal) => json<Meta>('/api/meta', s);
export const fetchStory = (s?: AbortSignal) => json<Story>('/api/story', s);
export const fetchPlace = (id: number, s?: AbortSignal) => json<Place>(`/api/places/${id}`, s);
export const fetchLocations = (s?: AbortSignal) => arrow('locations', s);
export const fetchSamples = (s?: AbortSignal) => arrow('samples', s);
export const fetchFacilities = (s?: AbortSignal) => arrow('facilities', s);
/** Training split per row of samples.arrow (0 train, 1 validation, 2 test), for the #dev map. */
export const fetchSplit = (s?: AbortSignal) => arrow('split', s);
export const fetchPredict = (p: { lat: number; lon: number; matrix: string; year: number }, s?: AbortSignal) =>
  json<Prediction>(`/api/predict?${new URLSearchParams(Object.entries(p).map(([k, v]) => [k, String(v)]))}`, s);
