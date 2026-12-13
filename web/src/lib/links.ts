import type { Lang } from './format';

/** Named sources and institutions: every mention in translated text links to its page (rendered by ui/Linked.svelte). */
const LINKS: Record<string, string | Record<Lang, string>> = {
  'PFAS Data Hub': 'https://pdh.cnrs.fr',
  'Forever Pollution Project': 'https://foreverpollution.eu',
  'Lucerne University of Applied Sciences and Arts (HSLU)': 'https://www.hslu.ch/en/',
  'Hochschule Luzern (HSLU)': 'https://www.hslu.ch/de-ch/',
  'Directive (EU) 2020/2184': 'https://eur-lex.europa.eu/eli/dir/2020/2184/oj/eng',
  'Richtlinie (EU) 2020/2184': 'https://eur-lex.europa.eu/eli/dir/2020/2184/oj/deu',
  OpenStreetMap: 'https://www.openstreetmap.org/copyright',
  Protomaps: 'https://protomaps.com',
  'Google Ireland Ltd': { en: 'https://policies.google.com/privacy?hl=en', de: 'https://policies.google.com/privacy?hl=de' },
  'Swiss Federal Data Protection and Information Commissioner (FDPIC)': 'https://www.edoeb.admin.ch/en',
  'Eidgenössischen Datenschutz- und Öffentlichkeitsbeauftragten (EDÖB)': 'https://www.edoeb.admin.ch/de',
};

const escape = (s: string) => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
// Longest name first, so a full name wins over a shorter one inside it.
const NAMES = new RegExp(`(${Object.keys(LINKS).sort((a, b) => b.length - a.length).map(escape).join('|')})`);

export type Part = { text: string; href?: string };

/** `text` cut into plain parts and linked names. */
export function linkify(text: string, lang: Lang): Part[] {
  // split keeps the captured names as their own parts
  return text.split(NAMES).filter(Boolean).map((s) => {
    const l = LINKS[s];
    return l === undefined ? { text: s } : { text: s, href: typeof l === 'string' ? l : l[lang] };
  });
}
