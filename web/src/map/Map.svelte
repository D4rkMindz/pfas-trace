<script lang="ts">
  import { MapboxOverlay } from '@deck.gl/mapbox';
  import * as maplibregl from 'maplibre-gl';
  import 'maplibre-gl/dist/maplibre-gl.css';
  import { Protocol } from 'pmtiles';
  import { FRANCE_BOUNDS, buildStyle } from './style';

  let { layers = [], onready }: { layers?: unknown[]; onready?: (m: maplibregl.Map, o: MapboxOverlay) => void } = $props();
  let el: HTMLDivElement;
  let overlay: MapboxOverlay | undefined;

  $effect(() => {
    const protocol = new Protocol();
    maplibregl.addProtocol('pmtiles', protocol.tile);
    const map = new maplibregl.Map({
      container: el, style: buildStyle(), center: [2.4, 46.6], zoom: 5.2, minZoom: 4, maxZoom: 14,
      maxBounds: [[FRANCE_BOUNDS[0][0] - 1, FRANCE_BOUNDS[0][1] - 1], [FRANCE_BOUNDS[1][0] + 1, FRANCE_BOUNDS[1][1] + 1]],
      attributionControl: { compact: true },
    });
    // A missing tile file only raises error events; the background and overlay keep working.
    map.on('error', () => {});
    overlay = new MapboxOverlay({ interleaved: true, layers: layers as never });
    map.addControl(overlay as never);
    onready?.(map, overlay);
    return () => { overlay?.finalize(); overlay = undefined; map.remove(); maplibregl.removeProtocol('pmtiles'); };
  });
  $effect(() => { overlay?.setProps({ layers: layers as never }); });
</script>

<div bind:this={el} class="map" role="application" aria-label="Map of PFAS measurements in France"></div>

<style>
  .map { position: fixed; inset: 0; background: var(--sea); }
</style>
