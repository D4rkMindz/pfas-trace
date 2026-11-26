import { concentration, count, percent } from './format';
import type { Level } from './levels';

/** Mirrors §8.3 of the design doc. JSON keys are snake_case, shares are 0..1 fractions. */
export interface BandStat { samples: number; detection_share: number; median: number }
export interface Story {
  places: { count: number; first_year: number; last_year: number; last_full_year: number; samples: number };
  below_detection: number;
  /** `code` joins to /api/meta matrices; `key` names the three water kinds chapter 3 reads. */
  matrices: { code: number; key: 'surface' | 'ground' | 'drinking' | 'soil' | 'sediment' | 'fish' | string; samples: number }[];
  sources: {
    classes: { producers: number; users: number; presumptive: number };
    groups: { group: string; count: number }[];
  };
  distance: { le5: BandStat; '5_25': BandStat; '25_50': BandStat; gt50: BandStat };
  years: { year: number; samples: number; detection_share: number }[];
  hotspot: { facility_id: number; name: string; city: string; lon: number; lat: number; median: number; samples: number } | null;
  model: { r2: number; rmse: number; typical_factor: number; level_mismatch_share: number };
  departements: { code: string; samples: number; shares: [number, number, number, number]; level: Level | null }[];
  guards: { near_higher: boolean; detection_rising: boolean };
}

export type MapState = {
  camera: { center: [number, number]; zoom: number } | 'hotspot';
  layers: { departements: boolean; dots: boolean; facilities: boolean; bands: boolean };
  mode: 'measured' | 'error';
  /** Matrix keys shown one after the other; empty shows all. */
  matrices: string[];
  dimGreen: boolean;
  /** Sweep the year range from the first year to the last. */
  sweepYears: boolean;
};

export interface Figure { value: number; fmt: (n: number) => string; caption: string }
export interface Chapter {
  id: string;
  title: string;
  guard?: keyof Story['guards'];
  text: (s: Story, guard: boolean) => string;
  figure?: (s: Story) => Figure;
  /** Visually hidden equivalent of what the map shows. */
  alt: (s: Story) => string;
  map: MapState;
}

/** The whole-country view. App fits FRANCE_BOUNDS to the viewport for it; center and zoom are the fallback. */
export const FRANCE = { center: [2.4, 46.6] as [number, number], zoom: 5.2 };
const base: MapState = { camera: FRANCE, layers: { departements: true, dots: false, facilities: false, bands: false }, mode: 'measured', matrices: [], dimGreen: false, sweepYears: false };
const withMap = (m: Partial<MapState>): MapState => ({ ...base, ...m });

const yearShare = (s: Story, y: number) => s.years.find((r) => r.year === y)?.detection_share ?? 0;
const peak = (s: Story) => s.years.reduce((a, b) => (b.samples > a.samples ? b : a), s.years[0] ?? { year: s.places.first_year, samples: 0, detection_share: 0 });
const matrixShare = (s: Story, key: string) => {
  const total = s.matrices.reduce((n, m) => n + m.samples, 0);
  return total ? s.matrices.filter((m) => m.key === key).reduce((n, m) => n + m.samples, 0) / total : 0;
};
const factor = (f: number) => f.toFixed(1).replace(/\.0$/, '');
const totalFacilities = (s: Story) => s.sources.classes.producers + s.sources.classes.users + s.sources.classes.presumptive;

export const CHAPTERS: Chapter[] = [
  {
    id: 'c1', title: 'Places tested',
    text: (s) => `Between ${s.places.first_year} and ${s.places.last_year}, labs tested ${count(s.places.count)} places in mainland France for PFAS. They took ${count(s.places.samples)} samples.`,
    figure: (s) => ({ value: s.places.count, fmt: count, caption: 'places tested' }),
    alt: (s) => `Map of mainland France with départements filled by their highest PFAS level. ${count(s.places.count)} places were tested.`,
    map: withMap({}),
  },
  {
    id: 'c2', title: 'Mostly below detection',
    text: (s) => `${percent(s.below_detection)} of those samples showed no PFAS above the lab's detection limit. Green means a lab looked and found nothing it could measure.`,
    figure: (s) => ({ value: s.below_detection, fmt: percent, caption: 'below detection' }),
    alt: (s) => `The same dots coloured by level. ${percent(s.below_detection)} of samples are level 1, drawn faded.`,
    map: withMap({ layers: { ...base.layers, dots: true }, dimGreen: true }),
  },
  {
    id: 'c3', title: 'Water types',
    text: (s) => `Most samples come from rivers and lakes (${percent(matrixShare(s, 'surface'))}) and from groundwater (${percent(matrixShare(s, 'ground'))}). Drinking water accounts for ${percent(matrixShare(s, 'drinking'))}. Soil, sediment and fish are measured in ng/kg, so they get a scale of their own.`,
    figure: (s) => ({ value: matrixShare(s, 'surface'), fmt: percent, caption: 'surface water' }),
    alt: (s) => `Dots shown for surface water, groundwater and drinking water in turn. Shares of all samples: ${percent(matrixShare(s, 'surface'))}, ${percent(matrixShare(s, 'ground'))} and ${percent(matrixShare(s, 'drinking'))}.`,
    map: withMap({ layers: { ...base.layers, dots: true }, matrices: ['surface', 'ground', 'drinking'] }),
  },
  {
    id: 'c4', title: 'The sources',
    text: (s) => `The data lists ${count(s.sources.classes.producers)} PFAS production sites, ${count(s.sources.classes.users)} known PFAS users and ${count(s.sources.classes.presumptive)} sites where PFAS use is likely: airports, fire training grounds, metal finishing, waste sites.`,
    figure: (s) => ({ value: totalFacilities(s), fmt: count, caption: 'listed sites' }),
    alt: (s) => `Facility pictograms by class: ${count(s.sources.classes.producers)} producers, ${count(s.sources.classes.users)} known users, ${count(s.sources.classes.presumptive)} likely users.`,
    map: withMap({ layers: { ...base.layers, facilities: true } }),
  },
  {
    id: 'c5', title: 'Distance matters', guard: 'near_higher',
    text: (s, near) => near
      ? `Within 5 km of a producer or known user, labs detected PFAS in ${percent(s.distance.le5.detection_share)} of samples. Beyond 50 km, that drops to ${percent(s.distance.gt50.detection_share)}.`
      : `Labs detected PFAS in ${percent(s.distance.le5.detection_share)} of samples within 5 km of a producer or known user and in ${percent(s.distance.gt50.detection_share)} beyond 50 km.`,
    figure: (s) => ({ value: s.distance.le5.detection_share, fmt: percent, caption: 'detected within 5 km' }),
    alt: (s) => `Rings at 5, 25 and 50 km around producers and known users. Detection share by distance: ${percent(s.distance.le5.detection_share)} up to 5 km, ${percent(s.distance['5_25'].detection_share)} from 5 to 25 km, ${percent(s.distance['25_50'].detection_share)} from 25 to 50 km, ${percent(s.distance.gt50.detection_share)} beyond 50 km.`,
    map: withMap({ layers: { ...base.layers, dots: true, facilities: true, bands: true } }),
  },
  {
    id: 'c6', title: 'Over time', guard: 'detection_rising',
    text: (s, rising) => {
      const f = s.places.first_year, lf = s.places.last_full_year, p = peak(s);
      const head = `Labs took ${count(s.years.find((r) => r.year === f)?.samples ?? 0)} samples in ${f} and ${count(p.samples)} in ${p.year}.`;
      return rising
        ? `${head} More testing finds more PFAS, so watch the share: ${percent(yearShare(s, f))} detected in ${f}, ${percent(yearShare(s, lf))} in ${lf}.`
        : percent(yearShare(s, f)) === percent(yearShare(s, lf))
          ? `${head} The share of detections stayed at ${percent(yearShare(s, lf))} from ${f} to ${lf}.`
          : `${head} The share of detections went from ${percent(yearShare(s, f))} in ${f} to ${percent(yearShare(s, lf))} in ${lf}.`;
    },
    figure: (s) => ({ value: yearShare(s, s.places.last_full_year), fmt: percent, caption: `detected in ${s.places.last_full_year}` }),
    alt: (s) => `Dots appear year by year from ${s.places.first_year} to ${s.places.last_year}. Detection share by year: ${s.years.map((y) => `${y.year} ${percent(y.detection_share)}`).join(', ')}.`,
    map: withMap({ layers: { ...base.layers, dots: true }, sweepYears: true }),
  },
  {
    id: 'c7', title: 'Close-up',
    text: (s) => s.hotspot
      ? `Around ${s.hotspot.name} in ${s.hotspot.city}, the median water sample within 5 km measured ${concentration(s.hotspot.median, 'ng/l')}. These are measurements near the site. Proving where PFAS came from takes more than distance.`
      : 'No production site in the data has enough water samples within 5 km to name a hotspot.',
    figure: (s) => s.hotspot ? { value: s.hotspot.median, fmt: (n) => concentration(n, 'ng/l'), caption: 'median within 5 km' } : { value: 0, fmt: () => '', caption: '' },
    alt: (s) => s.hotspot ? `The map zooms to ${s.hotspot.name} in ${s.hotspot.city}, with ${count(s.hotspot.samples)} water samples within 5 km.` : 'The map stays at France scale.',
    map: withMap({ camera: 'hotspot', layers: { ...base.layers, dots: true, facilities: true } }),
  },
  {
    id: 'c8', title: 'Can a model predict it?',
    text: (s) => `Our model predicts a sample's PFAS level from the industry around it. On places it never saw in training, it explains ${percent(s.model.r2)} of the variation. A typical prediction is off by a factor of ${factor(s.model.typical_factor)}. The solid dots mark predictions that missed by more than that.`,
    figure: (s) => ({ value: s.model.r2, fmt: percent, caption: 'variation explained' }),
    alt: (s) => `Dots coloured by level, solid where the model missed by more than a factor of ${factor(s.model.typical_factor)}. The model gets the level wrong for ${percent(s.model.level_mismatch_share)} of test samples.`,
    map: withMap({ layers: { ...base.layers, dots: true }, mode: 'error' }),
  },
  {
    id: 'c9', title: 'Your turn',
    text: () => { const t = typeof matchMedia === 'function' && matchMedia('(pointer: coarse)').matches ? 'Tap' : 'Click'; return `Your turn. ${t} anywhere in France to see the nearest PFAS sources and what the model expects there. ${t} a dot to see what labs measured.`; },
    alt: () => 'The free map opens with filters, a place inspector and a drop point for the model.',
    map: withMap({ layers: { ...base.layers, departements: false, dots: true, facilities: true } }),
  },
];

export const renderText = (c: Chapter, s: Story): string => c.text(s, c.guard ? s.guards[c.guard] : true);

export const chapterIndex = (hash: string): number => {
  const m = /^#c([1-9])$/.exec(hash);
  return m ? Number(m[1]) - 1 : -1;
};

const KEY = 'pfas-last-chapter';
export const loadLeft = (): number | null => {
  try { const v = Number(localStorage.getItem(KEY)); return v >= 0 && v < CHAPTERS.length && localStorage.getItem(KEY) !== null ? v : null; } catch { return null; }
};
export const saveLeft = (i: number): void => { try { localStorage.setItem(KEY, String(i)); } catch { /* private window */ } };
