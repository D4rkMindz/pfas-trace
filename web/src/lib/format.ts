export type Lang = 'en' | 'de';
const THIN = ' ';
// German writes a decimal comma; thousands stay thin spaces in both languages.
const decimal = (s: string, lang: Lang) => (lang === 'de' ? s.replace('.', ',') : s);
export const count = (n: number): string => Math.round(n).toString().replace(/\B(?=(\d{3})+(?!\d))/g, THIN);
export const percent = (share: number, lang: Lang): string => `${Math.round(share * 100)}${lang === 'de' ? THIN : ''}%`;
export const concentration = (v: number, unit: 'ng/l' | 'ng/kg', lang: Lang): string =>
  `${v >= 100 ? count(v) : decimal(v.toPrecision(2).replace(/\.0+$|(\.\d*[1-9])0+$/, '$1'), lang)}${THIN}${unit}`;
