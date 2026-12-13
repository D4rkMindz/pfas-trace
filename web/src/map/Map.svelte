<script lang="ts">
  import { t } from '../lib/i18n.svelte';
  import { MapboxOverlay } from '@deck.gl/mapbox';
  import * as maplibregl from 'maplibre-gl';
  import 'maplibre-gl/dist/maplibre-gl.css';
  // MapLibre 6 resolves its worker next to its own file, which a bundle does not ship: bundle the worker and point at it.
  import workerUrl from 'maplibre-gl/dist/maplibre-gl-worker.mjs?worker&url';
  import { Protocol } from 'pmtiles';
  import { untrack } from 'svelte';
  import { FRANCE_BOUNDS, buildStyle } from './style';

  let { layers = [], onready }: { layers?: unknown[]; onready?: (m: maplibregl.Map, o: MapboxOverlay) => void } = $props();
  let el: HTMLDivElement;
  let overlay: MapboxOverlay | undefined;

  maplibregl.setWorkerUrl(workerUrl);
  $effect(() => {
    const protocol = new Protocol();
    maplibregl.addProtocol('pmtiles', protocol.tile);
    const map = new maplibregl.Map({
      container: el, style: buildStyle(), center: [2.4, 46.6], zoom: 5.2, minZoom: 4, maxZoom: 14,
      // Generous bounds: MapLibre zooms in until the viewport fits inside maxBounds, so a tight box crops France on wide screens.
      maxBounds: [[FRANCE_BOUNDS[0][0] - 14, FRANCE_BOUNDS[0][1] - 7], [FRANCE_BOUNDS[1][0] + 14, FRANCE_BOUNDS[1][1] + 7]],
      attributionControl: { compact: true },
    });
    // MapLibre 6 dropped `map.transform`, which @deck.gl/mapbox 9.4 reads (viewport height) on every interleaved frame.
    (map as unknown as { transform?: { height: number } }).transform ??= { get height() { return map.getCanvas().clientHeight; } };
    // A missing tile file only raises error events; the background and overlay keep working.
    map.on('error', () => {});
    overlay = new MapboxOverlay({ interleaved: true, layers: untrack(() => layers) as never }); // untracked: a layer change must not rebuild the map
    map.addControl(overlay as never);
    untrack(() => onready?.(map, overlay!));
    return () => { overlay?.finalize(); overlay = undefined; map.remove(); maplibregl.removeProtocol('pmtiles'); };
  });
  $effect(() => { overlay?.setProps({ layers: layers as never }); });
</script>

<div bind:this={el} class="map" role="application" aria-label={t('map.aria')}></div>

<style>
  .map { position: fixed; inset: 0; background: var(--sea); }
</style>
