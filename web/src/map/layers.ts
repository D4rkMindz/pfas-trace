import { DataFilterExtension } from '@deck.gl/extensions';
import { GeoJsonLayer, ScatterplotLayer } from '@deck.gl/layers';
import { LEVEL_COLORS, type Level } from '../lib/levels';

const rgb = (hex: string): [number, number, number] => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16)) as [number, number, number];
export const LEVEL_RGB: Record<Level, [number, number, number]> = { 1: rgb(LEVEL_COLORS[1]), 2: rgb(LEVEL_COLORS[2]), 3: rgb(LEVEL_COLORS[3]), 4: rgb(LEVEL_COLORS[4]) };
const SLATE: [number, number, number] = [44, 58, 72];
const NONE: [number, number, number, number] = [0, 0, 0, 0];
/** Départements without samples: a flat neutral, named in the legend. */
export const NO_DATA: [number, number, number, number] = [200, 206, 212, 235];

/** Département fields: fill by level (optional meta `level`), 1 px white lines. */
export function departementLayer(geojson: unknown, levelByCode: Record<string, Level | null | undefined>, opacity = 1) {
  return new GeoJsonLayer({
    id: 'departements', data: geojson as never, pickable: false, opacity,
    getFillColor: (f: { properties: { code: string } }) => {
      const l = levelByCode[f.properties.code];
      return l ? [...LEVEL_RGB[l], 235] : l === null ? NO_DATA : NONE;
    },
    getLineColor: [255, 255, 255, 255], getLineWidth: 1, lineWidthUnits: 'pixels',
    updateTriggers: { getFillColor: levelByCode },
  } as never);
}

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

// Class 0 producer, 1 known user, 2 presumptive: ring radius and fill tell the class apart without colour.
const FAC_STYLE = [{ r: 5, fill: SLATE, ring: false }, { r: 4, fill: [255, 255, 255] as [number, number, number], ring: true }, { r: 3, fill: SLATE, ring: false }];
export function facilityLayer(f: { lon: Float32Array; lat: Float32Array; class: Uint8Array }, show: [boolean, boolean, boolean] = [true, true, true]) {
  // Hide-only toggles run on the GPU as a category filter, so hidden pictograms are not pickable either.
  return new ScatterplotLayer({
    id: 'facilities', pickable: true, data: { length: f.class.length } as never,
    getPosition: (_: unknown, { index }: { index: number }) => [f.lon[index]!, f.lat[index]!],
    getRadius: (_: unknown, { index }: { index: number }) => FAC_STYLE[f.class[index]!]!.r,
    getFillColor: (_: unknown, { index }: { index: number }) => [...FAC_STYLE[f.class[index]!]!.fill, 255],
    getLineColor: SLATE,
    radiusUnits: 'pixels', stroked: true, lineWidthUnits: 'pixels', getLineWidth: 1.5,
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

/** 5/25/50 km rings around the given points (ScatterplotLayer radius in metres). */
export function bandLayers(points: { lon: number; lat: number }[]) {
  return [50, 25, 5].map((km) => new ScatterplotLayer({
    id: `band-${km}`, data: points, getPosition: (p: { lon: number; lat: number }) => [p.lon, p.lat],
    radiusUnits: 'meters', getRadius: km * 1000, stroked: true, filled: false,
    lineWidthUnits: 'pixels', getLineWidth: 1, getLineColor: [...SLATE, 90], pickable: false,
  } as never));
}

/** Ring shown the moment a point is clicked, before the answer arrives. */
export function pendingRing(at: { lon: number; lat: number } | null) {
  return new ScatterplotLayer({
    id: 'pending', data: at ? [at] : [], getPosition: (p: { lon: number; lat: number }) => [p.lon, p.lat],
    radiusUnits: 'pixels', getRadius: 12, stroked: true, filled: false, lineWidthUnits: 'pixels', getLineWidth: 2, getLineColor: [...SLATE, 255],
  } as never);
}
