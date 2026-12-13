import { layers, namedFlavor } from '@protomaps/basemaps';
import type { StyleSpecification } from 'maplibre-gl';

// MapLibre cannot parse oklch(), so these are hex values matching --sea / --land in tokens.css.
const SEA = '#c9d8df';
const LAND = '#eaeff2';
export const FRANCE_BOUNDS: [[number, number], [number, number]] = [[-6.2, 40.6], [10.6, 52.1]];

const flavor = {
  ...namedFlavor('light'),
  background: SEA, earth: LAND, water: SEA,
  park_a: LAND, park_b: LAND, wood_a: LAND, wood_b: LAND, scrub_a: LAND, scrub_b: LAND,
  industrial: LAND, hospital: LAND, school: LAND, zoo: LAND, military: LAND, sand: LAND, beach: LAND,
  pedestrian: LAND, aerodrome: LAND, glacier: LAND, buildings: LAND,
  other: '#d9e1e5', minor_a: '#d9e1e5', minor_b: '#d9e1e5', minor_service: '#d9e1e5', link: '#d3dce1',
  major: '#cfd9de', highway: '#c6d1d7', railway: '#d9e1e5', boundaries: '#ffffff',
  roads_label_minor: '#6b7c88', roads_label_major: '#51626e',
  subplace_label: '#6b7c88', city_label: '#3d4d58', state_label: '#6b7c88', country_label: '#6b7c88',
  ocean_label: '#7f929d',
};

const keep = (id: string) => !/(^|_)(pois|buildings|landuse|landcover)/.test(id);

export function buildStyle(): StyleSpecification {
  const base = layers('protomaps', flavor, { lang: 'en' }).filter((l) => keep(l.id)).map((l) =>
    /^(roads|tunnel|bridges)/.test(l.id) ? { ...l, minzoom: Math.max(l.minzoom ?? 0, 9) } : l,
  );
  return {
    version: 8,
    glyphs: '/glyphs/{fontstack}/{range}.pbf',
    sprite: new URL('/sprites/light', location.href).href, // MapLibre rejects relative sprite URLs
    sources: { protomaps: { type: 'vector', url: 'pmtiles:///tiles/france.pmtiles', attribution: '<a href="https://www.openstreetmap.org/copyright">© OpenStreetMap</a>, <a href="https://protomaps.com">Protomaps</a>' } },
    layers: base as StyleSpecification['layers'],
  };
}
