<script lang="ts">
  import { fetchFacilities, fetchHealth, fetchLocations, fetchMeta, fetchSamples, fetchStory, type Columns, type Meta } from './lib/api';
  import { levelOf } from './lib/levels';
  import { LEVEL_RGB, departementLayer, facilityLayer, locationLayer, type LocationBuffers } from './map/layers';
  import MapView from './map/Map.svelte';
  import Legend from './ui/Legend.svelte';
  import LowerThird from './ui/LowerThird.svelte';
  import YearRuler from './ui/YearRuler.svelte';
  import type { FilterResult, SampleColumns } from './workers/filter';

  let status = $state('checking API...');
  let unavailable = $state(false);
  let from = $state(2010);
  let to = $state(2026);
  let meta = $state<Meta>();
  let places = $state<number>();
  let departements = $state<unknown>();
  let buffers = $state<LocationBuffers>();
  let facilities = $state<Columns>();
  let worker: Worker | undefined;

  const layers = $derived([
    departements && departementLayer(departements, Object.fromEntries((meta?.departements ?? []).map((d) => [d.code, d.level]))),
    buffers && locationLayer(buffers),
    facilities && facilityLayer(facilities as never),
  ].filter(Boolean));

  function paint(cols: Columns, r: FilterResult, m: Meta) {
    const n = r.has.length;
    const lon = cols.lon as Float32Array, lat = cols.lat as Float32Array;
    const positions = new Float32Array(2 * n), colors = new Uint8Array(4 * n), show = new Float32Array(n);
    const group = new Map<number, 'water' | 'solid'>(m.matrices.map((x) => [x.code, x.unit_group]));
    for (let i = 0; i < n; i++) {
      positions[2 * i] = lon[i]!; positions[2 * i + 1] = lat[i]!;
      show[i] = r.has[i]!;
      if (!r.has[i]) continue;
      const c = LEVEL_RGB[levelOf(r.value[i]!, group.get(r.matrix[i]!) ?? 'water', m.thresholds)];
      colors.set([c[0], c[1], c[2], 255], 4 * i);
    }
    buffers = { positions, colors, show, n };
  }

  $effect(() => {
    const ctl = new AbortController();
    const s = ctl.signal;
    const failed = (e: unknown) => {
      if (s.aborted) return;
      unavailable = true;
      status = `data unavailable (${e instanceof Error ? e.message : e})`;
    };
    fetchHealth(s).then((h) => (status = `API ${h.status}`), failed);
    fetch('/geo/departements.geojson', { signal: s }).then((r) => r.json()).then((g) => (departements = g), () => {});
    (async () => {
      const [m, , locs] = await Promise.all([fetchMeta(s), fetchStory(s), fetchLocations(s)]);
      meta = m;
      places = (locs.lon as Float32Array).length;
      const all = [...m.matrices.keys()].map((i) => m.matrices[i]!.code);
      // Background: samples and facilities, then the worker colours the dots.
      const [samples, fac] = await Promise.all([fetchSamples(s), fetchFacilities(s)]);
      facilities = fac;
      worker = new Worker(new URL('./workers/filter.ts', import.meta.url), { type: 'module' });
      const s0 = samples as unknown as SampleColumns;
      // slice: Arrow columns can share one buffer, so copy before transferring.
      const cols: SampleColumns = { location: s0.location.slice(), day: s0.day.slice(), matrix: s0.matrix.slice(), value: s0.value.slice(), predicted: s0.predicted.slice() };
      worker.onmessage = (e: MessageEvent<FilterResult>) => paint(locs, e.data, m);
      worker.postMessage({ init: { cols, n: places } }, [cols.location.buffer, cols.day.buffer, cols.matrix.buffer, cols.value.buffer, cols.predicted.buffer] as ArrayBuffer[]);
      worker.postMessage({ filter: { matrices: all, yearFrom: 2000, yearTo: 2100, colourMode: 'measured' } });
    })().catch(failed);
    return () => { ctl.abort(); worker?.terminate(); };
  });
</script>

<MapView {layers} />
<a class="skip" href="#map">Skip to the map</a>
<Legend cutoffs={meta?.thresholds.water ?? [100, 500]} />
<LowerThird figure={places?.toLocaleString('en').replace(/,/g, ' ') ?? '—'} caption="places tested">
  {#if unavailable}Data unavailable. The map shows France without measurements.{:else}Between 2010 and 2026, labs tested places in mainland France for PFAS.{/if}
  <span class="sr">{status}</span>
</LowerThird>
<YearRuler first={2010} last={2026} bind:from bind:to />

<style>
  :global(*, *::before, *::after) { box-sizing: border-box; }
  :global(html, body) { margin: 0; height: 100%; }
  .skip { position: fixed; top: var(--s-4); left: var(--s-4); z-index: 6; padding: var(--s-2) var(--s-3); background: var(--slate); color: var(--on-slate); font-size: var(--t-sm); border-radius: var(--radius); }
  .sr { position: absolute; width: 1px; height: 1px; overflow: hidden; clip-path: inset(50%); }
</style>
