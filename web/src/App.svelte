<script lang="ts">
  import type * as maplibregl from 'maplibre-gl';
  import { fetchFacilities, fetchHealth, fetchLocations, fetchMeta, fetchSamples, fetchSplit, fetchStory, type Columns, type Meta } from './lib/api';
  import { levelOf, type Level } from './lib/levels';
  import type { Story } from './lib/story';
  import { named, t } from './lib/i18n.svelte';
  import { FRANCE_BOUNDS } from './map/style';
  import { LEVEL_RGB, pendingRing, divergingRgb, facilityLayer, locationLayer, splitLayers, type LocationBuffers } from './map/layers';
  import MapView from './map/Map.svelte';
  import Controls from './ui/Controls.svelte';
  import Inspector from './ui/Inspector.svelte';
  import Legend from './ui/Legend.svelte';
  import Spinner from './ui/Spinner.svelte';
  import WhatIf from './ui/WhatIf.svelte';
  import YearRuler from './ui/YearRuler.svelte';
  import type { FilterResult, SampleColumns } from './workers/filter';

  let mapReady = $state(false);
  let status = $state('checking API...');
  let unavailable = $state(false);
  let from = $state(2010);
  let to = $state(2026);
  let meta = $state<Meta>();
  let story = $state<Story>();
  let buffers = $state<LocationBuffers>();
  let facilities = $state<Columns>();
  let result = $state<{ locs: Columns; r: FilterResult; m: Meta }>();
  let card = $state<{ kind: 'place'; id: number; origin: { x: number; y: number } } | { kind: 'point'; lon: number; lat: number } | null>(null);
  let inspector: Inspector | undefined = $state();
  let map: maplibregl.Map | undefined;
  // State, so the filter effect posts again once the worker has its data.
  let worker = $state<Worker>();
  let freeCodes = $state<number[]>([]);
  let freeMode = $state<'measured' | 'predicted' | 'error' | 'split'>('measured');
  let facShow = $state<[boolean, boolean, boolean]>([true, true, true]);
  // Hidden dev mode, reachable only as /map#dev: adds the training split as a colour mode.
  let dev = $state(location.hash === '#dev');
  let splitShow = $state<[boolean, boolean, boolean]>([true, true, true]);
  const reduce = () => matchMedia('(prefers-reduced-motion: reduce)').matches;

  const first = $derived(story?.places.first_year ?? 2010);
  const last = $derived(story?.places.last_year ?? 2026);

  const layers = $derived([
    card?.kind === 'point' && pendingRing(card),
    buffers && (freeMode === 'split' && result ? splitLayers(buffers, result.r.splits, splitShow) : locationLayer(buffers)),
    facilities && facilityLayer(facilities as never, facShow),
  ].flat().filter(Boolean));
  const splitCounts = $derived.by(() => {
    const c = [0, 0, 0];
    if (freeMode === 'split' && result) for (const m of result.r.splits) for (let s = 0; s < 3; s++) c[s]! += (m >> s) & 1;
    return c;
  });
  $effect(() => { if (!dev && freeMode === 'split') freeMode = 'measured'; });
  // The worker answers its last filter again once it has the split column.
  $effect(() => { if (dev && worker) fetchSplit().then((c) => worker?.postMessage({ split: (c.split as Uint8Array).slice() }), console.error); });

  // Dots are rebuilt from the worker result, so a colour mode change needs no refilter.
  $effect(() => {
    if (!result) return;
    const { locs, r, m } = result;
    const lon = locs.lon as Float32Array, lat = locs.lat as Float32Array;
    const n = r.has.length;
    const positions = new Float32Array(2 * n), colors = new Uint8Array(4 * n), show = new Float32Array(n);
    const group = new Map<number, 'water' | 'solid'>(m.matrices.map((x) => [x.code, x.unit_group]));
    const miss = Math.log(story?.model.typical_factor ?? 1);
    const unit = (code: number) => group.get(code) ?? 'water';
    for (let i = 0; i < n; i++) {
      positions[2 * i] = lon[i]!; positions[2 * i + 1] = lat[i]!;
      show[i] = r.has[i]!;
      if (!r.has[i]) continue;
      if (freeMode === 'error') { colors.set([...divergingRgb(r.colour[i]!, 2 * miss || 1), 255], 4 * i); continue; }
      const c = LEVEL_RGB[levelOf(freeMode === 'predicted' ? r.colour[i]! : r.value[i]!, unit(r.matrix[i]!), m.thresholds)];
      colors.set([c[0], c[1], c[2], 255], 4 * i);
    }
    buffers = { positions, colors, show, n };
    // Budget marks, read by the Playwright suite: worker round trip plus buffer build, and the first paint of dots.
    if (performance.getEntriesByName('filter-start').length) performance.measure('filter', 'filter-start');
    if (!performance.getEntriesByName('map-interactive').length) requestAnimationFrame(() => performance.mark('map-interactive'));
    mapReady = true;
  });

  $effect(() => {
    if (worker) performance.mark('filter-start');
    worker?.postMessage({ filter: { matrices: [...freeCodes], yearFrom: from, yearTo: to, colourMode: freeMode === 'split' ? 'measured' : freeMode } });
  });

  // The year range follows the data until the visitor drags the ruler.
  $effect(() => { from = first; to = last; });

  // Free map opens on the water group; the first meta arrival sets it once.
  $effect(() => { if (meta && !freeCodes.length) freeCodes = meta.matrices.filter((m) => m.unit_group === 'water').map((m) => m.code); });
  const freeGroup = $derived(meta?.matrices.find((m) => m.code === freeCodes[0])?.unit_group ?? 'water');
  const flyTo = (c: [string, number, number, string]) => (reduce() ? map?.jumpTo({ center: [c[1], c[2]], zoom: 11 }) : map?.flyTo({ center: [c[1], c[2]], zoom: 11 }));

  // GPU picking: one pickObject call, O(1) on the CPU. A miss is a what-if point.
  let overlay: { pickObject: (o: { x: number; y: number; radius: number; layerIds: string[] }) => { index: number } | null } | undefined;
  let crosshair = $state(false);
  let opener: Element | null = null;
  function pickAt(x: number, y: number, lon: number, lat: number) {
    opener = document.activeElement;
    performance.mark('inspector-start');
    const hit = overlay?.pickObject({ x, y, radius: 8, layerIds: ['locations', 'split-0', 'split-1', 'split-2'] });
    card = hit && hit.index >= 0 ? { kind: 'place', id: hit.index, origin: { x, y } } : { kind: 'point', lon, lat };
  }
  const onclick = (e: maplibregl.MapMouseEvent) => pickAt(e.point.x, e.point.y, e.lngLat.lng, e.lngLat.lat);
  // Keyboard: the canvas shows a crosshair while focused; arrows and +/- are MapLibre's own, Enter clicks the centre.
  function ready(m: maplibregl.Map, o: typeof overlay) {
    map = m; overlay = o; m.on('click', onclick);
    // The whole country fits the viewport (projector to phone), clear of the year ruler.
    const fit = m.cameraForBounds(FRANCE_BOUNDS, { padding: { top: 24, right: 24, bottom: 80, left: 24 } });
    if (fit?.center && fit.zoom !== undefined) m.jumpTo({ center: fit.center, zoom: fit.zoom });
    const c = m.getCanvas();
    // Keyboard focus only: a mouse click also focuses the canvas, and the pointer is its own crosshair.
    c.addEventListener('focus', () => (crosshair = c.matches(':focus-visible')));
    c.addEventListener('blur', () => (crosshair = false));
    c.addEventListener('keydown', (e) => {
      crosshair = true;
      if (e.key !== 'Enter') return;
      const p = m.project(m.getCenter());
      pickAt(p.x, p.y, m.getCenter().lng, m.getCenter().lat);
    });
  }
  const close = () => { card = null; (opener as HTMLElement | null)?.focus?.(); };
  $effect(() => {
    const h = (e: KeyboardEvent) => { if (e.key === 'Escape' && card) { if (inspector) inspector.fold(); else close(); } };
    addEventListener('keydown', h);
    return () => removeEventListener('keydown', h);
  });
  const groups = $derived(Object.fromEntries((meta?.source_groups ?? []).map((g) => [g.name, named(g.name, g.label)])));
  const matrixName = $derived(meta?.matrices.find((m) => m.code === freeCodes[0])?.name ?? '');

  $effect(() => {
    const ctl = new AbortController();
    const s = ctl.signal;
    const failed = (e: unknown) => {
      if (s.aborted) return;
      unavailable = true;
      status = e instanceof Error ? e.message : String(e);
    };
    fetchHealth(s).then((h) => (status = `API ${h.status}`), failed);
    // The story gives the year range and the model's typical error; the map works without it.
    fetchStory(s).then((x) => (story = x), () => {});
    (async () => {
      const [m, locs] = await Promise.all([fetchMeta(s), fetchLocations(s)]);
      meta = m;
      const n = (locs.lon as Float32Array).length;
      const [samples, fac] = await Promise.all([fetchSamples(s), fetchFacilities(s)]);
      facilities = fac;
      worker = new Worker(new URL('./workers/filter.ts', import.meta.url), { type: 'module' });
      const s0 = samples as unknown as SampleColumns;
      // slice: Arrow columns can share one buffer, so copy before transferring.
      const cols: SampleColumns = { location: s0.location.slice(), day: s0.day.slice(), matrix: s0.matrix.slice(), value: s0.value.slice(), predicted: s0.predicted.slice(), absent: s0.absent.slice() };
      worker.onmessage = (e: MessageEvent<FilterResult>) => (result = { locs, r: e.data, m });
      worker.postMessage({ init: { cols, n } }, [cols.location.buffer, cols.day.buffer, cols.matrix.buffer, cols.value.buffer, cols.predicted.buffer, cols.absent.buffer] as ArrayBuffer[]);
    })().catch(failed);
    return () => { ctl.abort(); worker?.terminate(); };
  });
</script>

<svelte:window onhashchange={() => (dev = location.hash === '#dev')} />
{#if crosshair}<div class="cross" aria-hidden="true"></div>{/if}
<svelte:head><title>{t('page.title', { title: t('nav.map') })}</title></svelte:head>
<a class="back" href="/">{t('map.back')}</a>
<MapView {layers} onready={(m, o) => ready(m, o as never)} />
<Legend sites cutoffs={meta?.thresholds[freeGroup] ?? [100, 500]} unit={freeGroup === 'solid' ? 'ng/kg' : 'ng/l'} group={freeGroup} />
{#if meta}
  <Controls matrices={meta.matrices} bind:codes={freeCodes} bind:mode={freeMode} bind:facilities={facShow} {dev} bind:splits={splitShow} {splitCounts} onfly={flyTo} />
{/if}
{#if card?.kind === 'place'}
  {#key card.id}<Inspector bind:this={inspector} id={card.id} origin={card.origin} onclose={close} {groups} />{/key}
{:else if card?.kind === 'point' && matrixName}
  <WhatIf lon={card.lon} lat={card.lat} matrix={matrixName} year={last} onclose={close} {groups} />
{/if}
{#if !mapReady && !unavailable}<div class="boot"><Spinner label={t('map.loading')} /></div>{/if}
<span class="sr" role="status">{unavailable ? t('map.unavailable', { error: status }) : ''}</span>
<YearRuler {first} {last} bind:from bind:to />

<style>
  :global(*, *::before, *::after) { box-sizing: border-box; }
  :global(html, body) { margin: 0; min-height: 100%; }
  .cross { position: fixed; left: 50%; top: 50%; inline-size: 2rem; block-size: 2rem; margin: -1rem 0 0 -1rem; z-index: 3; pointer-events: none; background: linear-gradient(var(--slate), var(--slate)) center / 2px 100% no-repeat, linear-gradient(var(--slate), var(--slate)) center / 100% 2px no-repeat; filter: drop-shadow(0 0 1px #fff) drop-shadow(0 0 1px #fff); }
  .back { position: fixed; top: var(--s-4); left: var(--s-4); z-index: 5; display: inline-flex; align-items: center; min-block-size: 2.25rem; padding: 0 var(--s-3); background: var(--slate); color: var(--on-slate); font-size: var(--t-sm); text-decoration: none; border-radius: var(--radius); box-shadow: var(--shadow-pop); }
  .back:hover { background: var(--slate-2); }
  .back:focus-visible { outline: 2px solid var(--focus); outline-offset: 2px; }
  @media (max-width: 45rem) { .back { left: var(--s-2); top: var(--s-2); } }
  .boot { position: fixed; inset: 0; z-index: 4; display: grid; place-items: center; background: var(--sea); pointer-events: none; }
  .sr { position: absolute; width: 1px; height: 1px; overflow: hidden; clip-path: inset(50%); }
</style>
