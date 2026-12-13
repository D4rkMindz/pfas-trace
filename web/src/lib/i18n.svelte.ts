import { en } from './i18n/en';
import { de, deNames } from './i18n/de';
import type { Lang } from './format';

export type Key = keyof typeof en;
const dicts = { en, de };
const known = (x: string | null | undefined): x is Lang => x === 'en' || x === 'de';

/** ?lang= first, then the stored choice, then the browser's languages (de* is German), else English. */
export function pickLang(search: string, stored: string | null, languages: readonly string[]): Lang {
  const q = new URLSearchParams(search).get('lang');
  if (known(q)) return q;
  if (known(stored)) return stored;
  const first = languages.map((l) => l.slice(0, 2).toLowerCase()).find(known);
  return first ?? 'en';
}

function initial(): Lang {
  let stored: string | null = null;
  try { stored = localStorage.getItem('lang'); } catch { /* blocked storage: no stored choice */ }
  return pickLang(typeof location === 'undefined' ? '' : location.search, stored, typeof navigator === 'undefined' ? [] : navigator.languages ?? []);
}

export const i18n = $state({ lang: initial() });

export function t(key: Key, vars: Record<string, string | number> = {}): string {
  let s: string = dicts[i18n.lang][key];
  for (const [k, v] of Object.entries(vars)) s = s.replaceAll(`{${k}}`, String(v));
  return s;
}

/** A matrix or source group by its API `name`, in the current language; `fallback` (default the name) when German has none. */
export const named = (name: string, fallback = name): string => (i18n.lang === 'de' ? deNames[name] : undefined) ?? fallback;

function apply() {
  if (typeof document === 'undefined') return;
  document.documentElement.lang = i18n.lang;
  document.querySelector('meta[name="description"]')?.setAttribute('content', t('meta.description'));
}
apply();

export function setLang(l: Lang) {
  i18n.lang = l;
  try { localStorage.setItem('lang', l); } catch { /* blocked storage: the choice lasts for this visit */ }
  apply();
}
