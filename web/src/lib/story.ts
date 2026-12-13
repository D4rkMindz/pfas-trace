import { concentration as conc, count, percent as pct } from './format';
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
  /** null for a feature table without the lab protocol columns */
  protocol: { programmes: number; known_share: number; substances_min: number; substances_median: number; substances_max: number } | null;
  /** chemicals, green_ok and pfas_ok are null for a champion that predicts the sum directly */
  model: { r2: number; rmse: number; typical_factor: number; level_mismatch_share: number; chemicals: number | null; green_ok: number | null; pfas_ok: number | null };
  departements: { code: string; samples: number; shares: [number, number, number, number]; level: Level | null }[];
  guards: { near_higher: boolean; detection_rising: boolean };
}

/** A value from /api/story, marked as live on the page (ui/Live.svelte). */
export interface LiveValue { live: string }
export type Part = string | LiveValue;
export interface Figure { value: number; fmt: (n: number) => string; caption: Part[] }
export interface Chapter {
  id: string;
  title: string;
  guard?: keyof Story['guards'];
  text: (s: Story, guard: boolean) => Part[];
  figure?: (s: Story) => Figure | undefined;
  /** Text equivalent of the chapter's figure (/api/story/<id>.svg). */
  alt: (s: Story) => string;
}

const concentration = (v: number, unit: 'ng/l' | 'ng/kg') => conc(v, unit, 'en');
const percent = (share: number) => pct(share, 'en');
export const yearShare = (s: Story, y: number) => s.years.find((r) => r.year === y)?.detection_share ?? 0;
export const peak = (s: Story) => s.years.reduce((a, b) => (b.samples > a.samples ? b : a), s.years[0] ?? { year: s.places.first_year, samples: 0, detection_share: 0 });
export const matrixShare = (s: Story, key: string) => {
  const total = s.matrices.reduce((n, m) => n + m.samples, 0);
  return total ? s.matrices.filter((m) => m.key === key).reduce((n, m) => n + m.samples, 0) / total : 0;
};
const factor = (f: number) => f.toFixed(1).replace(/\.0$/, '');
// A missing value (an older table or champion) shows as PLACEHOLDER, so the chapter still reads.
export const live = <T,>(fmt: (x: T) => string) => (x: T | null | undefined): LiveValue => ({ live: x == null ? 'PLACEHOLDER' : fmt(x) });
const n = live(count), pc = live(percent), yr = live((y: number) => String(y)), str = live((x: string) => x), fx = live(factor);
/** Template tag: interpolated live values stay marked, nested parts are spliced in, the rest is text. */
export const t = (strings: TemplateStringsArray, ...values: (Part | Part[])[]): Part[] =>
  strings.flatMap((x, i) => [x, ...(i < values.length ? [values[i]!].flat() : [])]).filter((x) => x !== '');
export const plain = (parts: Part[]): string => parts.map((x) => (typeof x === 'string' ? x : x.live)).join('');
export const totalFacilities = (s: Story) => s.sources.classes.producers + s.sources.classes.users + s.sources.classes.presumptive;

export const CHAPTERS: Chapter[] = [
  {
    id: 'c1', title: 'Places tested',
    text: (s) => t`Between ${yr(s.places.first_year)} and ${yr(s.places.last_year)}, labs tested ${n(s.places.count)} places in mainland France for PFAS. They took ${n(s.places.samples)} samples.`,
    figure: (s) => ({ value: s.places.count, fmt: count, caption: t`places tested` }),
    alt: (s) => `Map of mainland France with départements filled by their highest PFAS level. ${count(s.places.count)} places were tested.`,
  },
  {
    id: 'c2', title: 'Mostly below detection',
    text: (s) => t`${pc(s.below_detection)} of those samples showed no PFAS above the lab's detection limit. Green means a lab looked and found nothing it could measure among the chemicals it looked for.`,
    figure: (s) => ({ value: s.below_detection, fmt: percent, caption: t`below detection` }),
    alt: (s) => `Map of mainland France in 10 km cells coloured by level. ${percent(s.below_detection)} of samples showed nothing above the detection limit; cells where that holds for nine in ten samples are faded.`,
  },
  {
    id: 'c3', title: 'Water types',
    text: (s) => t`Most samples come from rivers and lakes (${pc(matrixShare(s, 'surface'))}) and from groundwater (${pc(matrixShare(s, 'ground'))}). Drinking water makes up ${pc(matrixShare(s, 'drinking'))}. Soil, sediment and fish are measured in ng/kg, so they get a scale of their own.`,
    figure: (s) => ({ value: matrixShare(s, 'surface'), fmt: percent, caption: t`surface water` }),
    alt: (s) => `Three small maps: surface water, groundwater and drinking water, each in 10 km cells by level. Shares of all samples: ${percent(matrixShare(s, 'surface'))}, ${percent(matrixShare(s, 'ground'))} and ${percent(matrixShare(s, 'drinking'))}.`,
  },
  {
    id: 'c4', title: 'The sources',
    text: (s) => t`The data lists ${n(s.sources.classes.producers)} PFAS production sites, ${n(s.sources.classes.users)} known PFAS users and ${n(s.sources.classes.presumptive)} sites where PFAS use is likely: airports, fire training grounds, metal finishing, waste sites.`,
    figure: (s) => ({ value: totalFacilities(s), fmt: count, caption: t`listed sites` }),
    alt: (s) => `Map of the listed sites by class: ${count(s.sources.classes.producers)} producers, ${count(s.sources.classes.users)} known users, ${count(s.sources.classes.presumptive)} likely users.`,
  },
  {
    id: 'c5', title: 'Distance matters', guard: 'near_higher',
    text: (s, near) => near
      ? t`Within 5 km of a producer or known user, labs detected PFAS in ${pc(s.distance.le5.detection_share)} of samples. Beyond 50 km, that drops to ${pc(s.distance.gt50.detection_share)}.`
      : t`Labs detected PFAS in ${pc(s.distance.le5.detection_share)} of samples within 5 km of a producer or known user and in ${pc(s.distance.gt50.detection_share)} beyond 50 km.`,
    figure: (s) => ({ value: s.distance.le5.detection_share, fmt: percent, caption: t`detected within 5 km` }),
    alt: (s) => `Bars of the detection share by distance, next to a map with rings at 5, 25 and 50 km around one production site. Detection share: ${percent(s.distance.le5.detection_share)} up to 5 km, ${percent(s.distance['5_25'].detection_share)} from 5 to 25 km, ${percent(s.distance['25_50'].detection_share)} from 25 to 50 km, ${percent(s.distance.gt50.detection_share)} beyond 50 km.`,
  },
  {
    id: 'c6', title: 'Over time', guard: 'detection_rising',
    text: (s, rising) => {
      const f = s.places.first_year, lf = s.places.last_full_year, p = peak(s);
      const head = t`Labs took ${n(s.years.find((r) => r.year === f)?.samples ?? 0)} samples in ${yr(f)} and ${n(p.samples)} in ${yr(p.year)}.`;
      return rising
        ? t`${head} More testing finds more PFAS, so compare the shares: ${pc(yearShare(s, f))} detected in ${yr(f)}, ${pc(yearShare(s, lf))} in ${yr(lf)}.`
        : percent(yearShare(s, f)) === percent(yearShare(s, lf))
          ? t`${head} The share of detections stayed at ${pc(yearShare(s, lf))} from ${yr(f)} to ${yr(lf)}.`
          : t`${head} The share of detections went from ${pc(yearShare(s, f))} in ${yr(f)} to ${pc(yearShare(s, lf))} in ${yr(lf)}.`;
    },
    figure: (s) => ({ value: yearShare(s, s.places.last_full_year), fmt: percent, caption: t`detected in ${yr(s.places.last_full_year)}` }),
    alt: (s) => `Chart of samples per year from ${s.places.first_year} to ${s.places.last_year}, with the share of detections as a line. Detection share by year: ${s.years.map((y) => `${y.year} ${percent(y.detection_share)}`).join(', ')}.`,
  },
  {
    id: 'c7', title: 'Close-up',
    text: (s) => s.hotspot
      ? t`Around ${str(s.hotspot.name)} in ${str(s.hotspot.city)}, the median water sample within 5 km measured ${str(concentration(s.hotspot.median, 'ng/l'))}. These are measurements near the site. Proving where PFAS came from takes more than distance.`
      : t`No production site in the data has enough water samples within 5 km to name a hotspot.`,
    figure: (s) => s.hotspot ? { value: s.hotspot.median, fmt: (v) => concentration(v, 'ng/l'), caption: t`median within 5 km` } : undefined,
    alt: (s) => s.hotspot ? `Close-up map of ${s.hotspot.name} in ${s.hotspot.city} with a 5 km ring and ${count(s.hotspot.samples)} water samples inside it, coloured by level.` : 'No close-up map.',
  },
  {
    id: 'labs', title: 'Not every lab looks for the same chemicals',
    text: (s) => t`PFAS is a family of chemicals, not one. The samples come from ${n(s.protocol?.programmes)} monitoring programmes, and each lab picks its own list. For the ${pc(s.protocol?.known_share)} of samples whose list is known, labs analysed between ${n(s.protocol?.substances_min)} and ${n(s.protocol?.substances_max)} chemicals, ${n(s.protocol?.substances_median)} in the median sample. A lab that looks for more chemicals can find more, so the same water can give different sums. The programme, the list and even the month of sampling change what a lab reports. They describe the lab, not the place, and a point on the map has none of them, so the model never takes them as inputs. From the lists it learns only which chemicals a lab at a place would look for.`,
    figure: (s) => ({ value: s.protocol?.substances_max ?? 0, fmt: count, caption: t`chemicals on the longest list` }),
    alt: () => 'No figure.',
  },
  {
    id: 'c8', title: 'Can a model predict it?',
    text: (s) => t`Our model predicts each of ${n(s.model.chemicals)} chemicals on its own, from the industry around a place, what was sampled and the year. For each chemical it answers three questions: would a lab there analyse it, would it detect it, and how much would it find? A sample teaches the model only the chemicals its lab analysed. Adding up the answers gives what a typical lab at that place would measure. On places it never saw in training, that sum explains ${pc(s.model.r2)} of the variation. A typical prediction is off by a factor of ${fx(s.model.typical_factor)}. A separate step decides whether labs at a place would find no PFAS at all. It labels ${pc(s.model.green_ok)} of the test samples where labs found nothing as green, and ${pc(s.model.pfas_ok)} of those with PFAS as not green. Only a model that gets both right at least 80% of the time is served. Among those, the one with the smallest error wins. On the map, solid cells mark places where it missed by more than a factor of ${fx(s.model.typical_factor)}.`,
    figure: (s) => ({ value: s.model.r2, fmt: percent, caption: t`variation explained` }),
    alt: (s) => `Map in 10 km cells coloured by level, solid where the model missed by more than a factor of ${factor(s.model.typical_factor)}. The model gets the level wrong for ${percent(s.model.level_mismatch_share)} of test samples.`,
  },
  {
    id: 'c9', title: 'Your turn',
    text: () => { const x = typeof matchMedia === 'function' && matchMedia('(pointer: coarse)').matches ? 'tap' : 'click'; return t`Open the map and ${x} anywhere in France to see the nearest PFAS sources and what the model expects there, or ${x} a dot to see what labs measured.`; },
    alt: () => 'The map opens with filters, place details and a point you can drop to ask the model.',
  },
];

export const renderParts = (c: Chapter, s: Story): Part[] => c.text(s, c.guard ? s.guards[c.guard] : true);
export const renderText = (c: Chapter, s: Story): string => plain(renderParts(c, s));
