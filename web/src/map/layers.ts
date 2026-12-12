import { DataFilterExtension } from '@deck.gl/extensions';
import { IconLayer, ScatterplotLayer } from '@deck.gl/layers';
import { LEVEL_COLORS, type Level } from '../lib/levels';

const rgb = (hex: string): [number, number, number] => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16)) as [number, number, number];
export const LEVEL_RGB: Record<Level, [number, number, number]> = { 1: rgb(LEVEL_COLORS[1]), 2: rgb(LEVEL_COLORS[2]), 3: rgb(LEVEL_COLORS[3]), 4: rgb(LEVEL_COLORS[4]) };
const SLATE: [number, number, number] = [44, 58, 72];

export interface LocationBuffers {
  /** interleaved lon,lat float32 */
  positions: Float32Array;
  /** rgba uint8, 4 per location */
  colors: Uint8Array;
  /** 1 = shown, 0 = hidden (GPU filter) */
  show: Float32Array;
  n: number;
}

/** Binary attributes only; hide-only filtering runs on the GPU. */
export function locationLayer(b: LocationBuffers, visible = true) {
  return new ScatterplotLayer({
    id: 'locations', visible, pickable: true,
    data: { length: b.n, attributes: {
      getPosition: { value: b.positions, size: 2 },
      getFillColor: { value: b.colors, size: 4, normalized: true },
      getFilterValue: { value: b.show, size: 1 },
    } } as never,
    radiusUnits: 'pixels', getRadius: 3.5, radiusMinPixels: 2, stroked: true, lineWidthUnits: 'pixels', getLineWidth: 0.75, getLineColor: [255, 255, 255, 200],
    getFilterValue: 1, filterRange: [1, 1], extensions: [new DataFilterExtension({ filterSize: 1 })],
  } as never);
}

/** #dev map: training split per location. Train is the outer ring and test the dot on top, so a place in several splits shows every one. */
export const SPLITS = [
  { label: 'Train', rgb: [150, 160, 170], radius: 7 },
  { label: 'Validation', rgb: [148, 58, 118], radius: 5 },
  { label: 'Test', rgb: [38, 98, 160], radius: 3.5 },
] as const;
export function splitLayers(b: LocationBuffers, splits: Uint8Array, show: readonly boolean[]) {
  return SPLITS.map(({ rgb, radius }, s) => {
    const on = new Float32Array(b.n);
    if (show[s]) for (let i = 0; i < b.n; i++) on[i] = (splits[i]! >> s) & 1;
    return new ScatterplotLayer({
      id: `split-${s}`, pickable: true,
      data: { length: b.n, attributes: { getPosition: { value: b.positions, size: 2 }, getFilterValue: { value: on, size: 1 } } } as never,
      getFillColor: [...rgb, 255], radiusUnits: 'pixels', getRadius: radius, stroked: true, lineWidthUnits: 'pixels', getLineWidth: 0.75, getLineColor: [255, 255, 255, 200],
      getFilterValue: 1, filterRange: [1, 1], extensions: [new DataFilterExtension({ filterSize: 1 })],
    } as never);
  });
}

// Class 0 producer (factory), 1 known user (drop), 2 likely user (triangle). One stroke weight; the white halo is a wider stroke under the slate one.
const PATHS = ['M4 20V10.5l5 3v-3l5 3V4h5v16z', 'M12 3.5C9 7.5 6 11 6 14.5a6 6 0 0 0 12 0C18 11 15 7.5 12 3.5z', 'M12 5 20 19H4z'];
const SLATE_HEX = '#2c3a48';
const shape = (i: number, dx: number) => `<g transform="translate(${dx})" stroke-linejoin="round"><path d="${PATHS[i]}" fill="none" stroke="#fff" stroke-width="4.5"/><path d="${PATHS[i]}" fill="${i === 2 ? '#fff' : SLATE_HEX}" stroke="${SLATE_HEX}" stroke-width="1.75"/></g>`;
/** Inline SVG source of one pictogram, also used by the legend. */
export const facilityIconSvg = (i: number) => `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" aria-hidden="true">${shape(i, 0)}</svg>`;
const ATLAS = `data:image/svg+xml;utf8,${encodeURIComponent(`<svg xmlns="http://www.w3.org/2000/svg" width="288" height="96" viewBox="0 0 72 24">${[0, 1, 2].map((i) => shape(i, i * 24)).join('')}</svg>`)}`;
const ICON_MAPPING = Object.fromEntries(['producer', 'user', 'likely'].map((k, i) => [k, { x: i * 96, y: 0, width: 96, height: 96 }]));
const ICON_NAMES = ['producer', 'user', 'likely'];
export function facilityLayer(f: { lon: Float32Array; lat: Float32Array; class: Uint8Array }, show: [boolean, boolean, boolean] = [true, true, true]) {
  // Hide-only toggles run on the GPU as a category filter, so hidden pictograms are not pickable either.
  return new IconLayer({
    id: 'facilities', pickable: true, data: { length: f.class.length } as never,
    iconAtlas: ATLAS, iconMapping: ICON_MAPPING,
    getIcon: (_: unknown, { index }: { index: number }) => ICON_NAMES[f.class[index]!]!,
    getPosition: (_: unknown, { index }: { index: number }) => [f.lon[index]!, f.lat[index]!],
    getSize: 18, sizeUnits: 'pixels',
    getFilterCategory: (_: unknown, { index }: { index: number }) => f.class[index]!,
    filterCategories: [0, 1, 2].filter((c) => show[c]),
    extensions: [new DataFilterExtension({ filterSize: 0, categorySize: 1 })],
  } as never);
}

/** Diverging error scale: measured above prediction (positive) vs below it (negative). Equal lightness at the ends. */
export const DIVERGE = { neg: [38, 98, 160], mid: [236, 236, 232], pos: [148, 58, 118] } as const;
export function divergingRgb(err: number, span: number): [number, number, number] {
  const t = Math.max(-1, Math.min(1, err / span));
  const end = t < 0 ? DIVERGE.neg : DIVERGE.pos, k = Math.abs(t);
  return [0, 1, 2].map((i) => Math.round(DIVERGE.mid[i]! + (end[i]! - DIVERGE.mid[i]!) * k)) as [number, number, number];
}

/** Ring shown the moment a point is clicked, before the answer arrives. */
export function pendingRing(at: { lon: number; lat: number } | null) {
  return new ScatterplotLayer({
    id: 'pending', data: at ? [at] : [], getPosition: (p: { lon: number; lat: number }) => [p.lon, p.lat],
    radiusUnits: 'pixels', getRadius: 12, stroked: true, filled: false, lineWidthUnits: 'pixels', getLineWidth: 2, getLineColor: [...SLATE, 255],
  } as never);
}
