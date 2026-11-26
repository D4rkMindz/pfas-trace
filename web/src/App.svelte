<script lang="ts">
  import type * as maplibregl from 'maplibre-gl';
  import { fetchFacilities, fetchHealth, fetchLocations, fetchMeta, fetchSamples, fetchStory, type Columns, type Meta } from './lib/api';
  import { levelOf, type Level } from './lib/levels';
  import { animate } from './lib/spring';
  import { CHAPTERS, FRANCE, chapterIndex, loadLeft, saveLeft, type Story } from './lib/story';
  import { FRANCE_BOUNDS } from './map/style';
  import { LEVEL_RGB, bandLayers, pendingRing, divergingRgb, departementLayer, facilityLayer, hotspotLabel, locationLayer, type LocationBuffers } from './map/layers';
  import MapView from './map/Map.svelte';
  import Controls from './ui/Controls.svelte';
  import Inspector from './ui/Inspector.svelte';
  import Legend from './ui/Legend.svelte';
  import WhatIf from './ui/WhatIf.svelte';
  import SkipLink from './ui/SkipLink.svelte';
  import StoryCaption from './ui/StoryCaption.svelte';
  import StoryChapters from './ui/StoryChapters.svelte';
  import YearRuler from './ui/YearRuler.svelte';
  import type { FilterResult, SampleColumns } from './workers/filter';

  let status = $state('checking API...');
  let unavailable = $state(false);
  let from = $state(2010);
  let to = $state(2026);
  let meta = $state<Meta>();
  let story = $state<Story>();
  let departements = $state<unknown>();
  let buffers = $state<LocationBuffers>();
  let facilities = $state<Columns>();
  let result = $state<{ locs: Columns; r: FilterResult; m: Meta }>();
  let card = $state<{ kind: 'place'; id: number; origin: { x: number; y: number } } | { kind: 'point'; lon: number; lat: number } | null>(null);
  let inspector: Inspector | undefined = $state();
  let map: maplibregl.Map | undefined;
  // State, so the filter effect posts again once the worker has its data.
  let worker = $state<Worker>();
  let chapters: StoryChapters | undefined = $state();
  let active = $state(Math.max(0, chapterIndex(location.hash)));
  let free = $state(location.hash === '#map');
  let cycle = $state<string | undefined>();
  let freeCodes = $state<number[]>([]);
  let freeMode = $state<'measured' | 'predicted' | 'error'>('measured');
  let facShow = $state<[boolean, boolean, boolean]>([true, true, true]);
  const left = location.hash === '#map' || chapterIndex(location.hash) >= 0 ? null : loadLeft();
  const reduce = () => matchMedia('(prefers-reduced-motion: reduce)').matches;

  const ms = $derived(CHAPTERS[free ? CHAPTERS.length - 1 : active]!.map);
  const first = $derived(story?.places.first_year ?? 2010);
  const last = $derived(story?.places.last_year ?? 2026);
  const levels = $derived(Object.fromEntries((story?.departements ?? []).map((d) => [d.code, d.level])) as Record<string, Level | null>);
  const mode = $derived(free ? freeMode : ms.mode);
  const codes = $derived.by(() => {
    if (free) return freeCodes;
    const keys = cycle ? [cycle] : ms.matrices;
    return (keys.length ? story?.matrices.filter((m) => keys.includes(m.key)) : story?.matrices)?.map((m) => m.code) ?? meta?.matrices.map((m) => m.code) ?? [];
  });
  const sources = $derived.by(() => {
    const f = facilities as { lon: Float32Array; lat: Float32Array; class: Uint8Array } | undefined;
    if (!f) return [];
    return Array.from(f.class, (c, i) => ({ c, lon: f.lon[i]!, lat: f.lat[i]! })).filter((p) => p.c < 2);
  });

  const layers = $derived([
    card?.kind === 'point' && pendingRing(card),
    ms.layers.departements && departements && departementLayer(departements, levels, ms.layers.dots ? 0.35 : 1),
    ms.layers.dots && buffers && locationLayer(buffers),
    ms.layers.bands && sources.length > 0 && bandLayers(sources),
    !free && ms.camera === 'hotspot' && story?.hotspot && [bandLayers([story.hotspot], [5]), hotspotLabel(story.hotspot)],
    ms.layers.facilities && facilities && facilityLayer(facilities as never, free ? facShow : [true, true, true]),
  ].flat().filter(Boolean));

  // Dots are rebuilt from the worker result so a chapter can dim or sharpen them without a refilter.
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
      if (free && mode === 'error') { colors.set([...divergingRgb(r.colour[i]!, 2 * miss || 1), 255], 4 * i); continue; }
      const lvl = levelOf(mode === 'predicted' && free ? r.colour[i]! : r.value[i]!, unit(r.matrix[i]!), m.thresholds);
      const c = LEVEL_RGB[lvl];
      const a = ms.mode === 'error' && !free ? (Math.abs(r.colour[i]!) > miss ? 255 : 60) : ms.dimGreen && lvl === 1 && !free ? 70 : 255;
      colors.set([c[0], c[1], c[2], a], 4 * i);
    }
    buffers = { positions, colors, show, n };
    // Budget marks, read by the Playwright suite: worker round trip plus buffer build, and the first paint of dots.
    if (performance.getEntriesByName('filter-start').length) performance.measure('filter', 'filter-start');
    if (!performance.getEntriesByName('map-interactive').length) requestAnimationFrame(() => performance.mark('map-interactive'));
  });

  $effect(() => {
    if (worker) performance.mark('filter-start');
    worker?.postMessage({ filter: { matrices: [...codes], yearFrom: from, yearTo: to, colourMode: free ? mode : ms.mode === 'error' ? 'error' : 'measured' } });
  });

  // Camera: one focal move per chapter, a cut under prefers-reduced-motion.
  $effect(() => {
    const cam = ms.camera === 'hotspot' ? (story?.hotspot ? { center: [story.hotspot.lon, story.hotspot.lat] as [number, number], zoom: 10 } : CHAPTERS[0]!.map.camera as { center: [number, number]; zoom: number }) : ms.camera;
    if (!map) return;
    // The country view fits the viewport (projector to phone), clear of the caption and year ruler.
    const fit = cam === FRANCE ? map.cameraForBounds(FRANCE_BOUNDS, { padding: { top: 24, right: 24, bottom: 140, left: 24 } }) : undefined;
    const o = fit?.center && fit.zoom !== undefined ? { center: fit.center, zoom: fit.zoom } : { center: cam.center, zoom: cam.zoom };
    if (reduce()) map.jumpTo(o); else map.flyTo({ ...o, essential: false });
  });

  // Chapter 3 shows one water type at a time.
  $effect(() => {
    const keys = ms.matrices;
    if (free || !keys.length) { cycle = undefined; return; }
    let i = 0;
    cycle = keys[0];
    const id = setInterval(() => (cycle = keys[++i % keys.length]), 1800);
    return () => clearInterval(id);
  });

  // Chapter 6 sweeps the year range; every other chapter shows all years.
  $effect(() => {
    from = first;
    if (!ms.sweepYears || free || reduce()) { to = last; return; }
    return animate(first, last, (v) => (to = Math.round(v)));
  });

  $effect(() => {
    if (free) { history.replaceState(null, '', '#map'); return; }
    history.replaceState(null, '', `#c${active + 1}`);
    saveLeft(active);
  });

  $effect(() => {
    const h = () => (free = location.hash === '#map');
    addEventListener('hashchange', h);
    return () => removeEventListener('hashchange', h);
  });

  // Return to the chapter in the URL once the story has rendered.
  $effect(() => {
    if (story && !free && chapterIndex(location.hash) > 0) queueMicrotask(() => chapters?.go(active));
  });

  // Free map opens on the water group; the first meta arrival sets it once.
  $effect(() => { if (meta && !freeCodes.length) freeCodes = meta.matrices.filter((m) => m.unit_group === 'water').map((m) => m.code); });
  const freeGroup = $derived(meta?.matrices.find((m) => m.code === freeCodes[0])?.unit_group ?? 'water');
  const flyTo = (c: [string, number, number, string]) => (reduce() ? map?.jumpTo({ center: [c[1], c[2]], zoom: 11 }) : map?.flyTo({ center: [c[1], c[2]], zoom: 11 }));

  // GPU picking: one pickObject call, O(1) on the CPU. A miss is a what-if point.
  let overlay: { pickObject: (o: { x: number; y: number; radius: number; layerIds: string[] }) => { index: number } | null } | undefined;
  let crosshair = $state(false);
  let opener: Element | null = null;
  function pickAt(x: number, y: number, lon: number, lat: number) {
    if (!free) return;
    opener = document.activeElement;
    performance.mark('inspector-start');
    const hit = overlay?.pickObject({ x, y, radius: 8, layerIds: ['locations'] });
    card = hit && hit.index >= 0 ? { kind: 'place', id: hit.index, origin: { x, y } } : { kind: 'point', lon, lat };
  }
  const onclick = (e: maplibregl.MapMouseEvent) => pickAt(e.point.x, e.point.y, e.lngLat.lng, e.lngLat.lat);
  // Keyboard: the canvas shows a crosshair while focused; arrows and +/- are MapLibre's own, Enter clicks the centre.
  function ready(m: maplibregl.Map, o: typeof overlay) {
    map = m; overlay = o; m.on('click', onclick);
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
  $effect(() => { if (!free) card = null; });
  const groups = $derived(Object.fromEntries((meta?.source_groups ?? []).map((g) => [g.name, g.label])));
  const WATER = { surface: 'Surface water', ground: 'Groundwater', drinking: 'Drinking water' } as Record<string, string>;
  const matrixName = $derived(meta?.matrices.find((m) => m.code === freeCodes[0])?.name ?? '');

  function skip() {
    free = true;
    // After the link's own navigation, which would otherwise take the focus back.
    setTimeout(() => (document.querySelector('.maplibregl-canvas') as HTMLElement | null)?.focus());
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
    // The story is optional for the map: without it the chapters stay hidden.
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
      const cols: SampleColumns = { location: s0.location.slice(), day: s0.day.slice(), matrix: s0.matrix.slice(), value: s0.value.slice(), predicted: s0.predicted.slice() };
      worker.onmessage = (e: MessageEvent<FilterResult>) => (result = { locs, r: e.data, m });
      worker.postMessage({ init: { cols, n } }, [cols.location.buffer, cols.day.buffer, cols.matrix.buffer, cols.value.buffer, cols.predicted.buffer] as ArrayBuffer[]);
    })().catch(failed);
    return () => { ctl.abort(); worker?.terminate(); };
  });
</script>

{#if crosshair && free}<div class="cross" aria-hidden="true"></div>{/if}
<SkipLink onskip={skip} />
<MapView {layers} onready={(m, o) => ready(m, o as never)} />
<Legend sites={ms.layers.facilities} cutoffs={meta?.thresholds[freeGroup] ?? [100, 500]} unit={free && freeGroup === 'solid' ? 'ng/kg' : 'ng/l'} group={free ? freeGroup : 'water'} />
{#if free && meta}
  <Controls matrices={meta.matrices} bind:codes={freeCodes} bind:mode={freeMode} bind:facilities={facShow} onfly={flyTo} />
{/if}
{#if story && !free}
  <StoryChapters bind:this={chapters} {story} bind:active {left} />
  <StoryCaption chapter={CHAPTERS[active]!} {story} />
{/if}
{#if free && card?.kind === 'place'}
  {#key card.id}<Inspector bind:this={inspector} id={card.id} origin={card.origin} onclose={close} {groups} />{/key}
{:else if free && card?.kind === 'point' && matrixName}
  <WhatIf lon={card.lon} lat={card.lat} matrix={matrixName} year={last} onclose={close} {groups} />
{/if}
<span class="sr" role="status">{unavailable ? status : ''}</span>
{#if !free && cycle}<p class="cyc" aria-hidden="true">{WATER[cycle] ?? cycle}</p>{/if}
<YearRuler {first} {last} bind:from bind:to />

<style>
  :global(*, *::before, *::after) { box-sizing: border-box; }
  :global(html, body) { margin: 0; min-height: 100%; }
  .cross { position: fixed; left: 50%; top: 50%; inline-size: 2rem; block-size: 2rem; margin: -1rem 0 0 -1rem; z-index: 3; pointer-events: none; background: linear-gradient(var(--slate), var(--slate)) center / 2px 100% no-repeat, linear-gradient(var(--slate), var(--slate)) center / 100% 2px no-repeat; filter: drop-shadow(0 0 1px #fff) drop-shadow(0 0 1px #fff); }
  .cyc { position: fixed; top: 5rem; left: var(--s-4); z-index: 4; margin: 0; padding: var(--s-1) var(--s-3); background: var(--land); color: var(--ink); font: 600 var(--t-sm)/1.4 var(--font-caption); text-transform: uppercase; letter-spacing: 0.04em; border-radius: var(--radius); box-shadow: var(--shadow-pop); }
  @media (max-width: 40rem) { .cyc { top: 7rem; left: var(--s-2); } }
  .sr { position: absolute; width: 1px; height: 1px; overflow: hidden; clip-path: inset(50%); }
</style>
