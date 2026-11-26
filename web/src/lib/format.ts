const THIN = ' ';
export const count = (n: number): string => Math.round(n).toString().replace(/\B(?=(\d{3})+(?!\d))/g, THIN);
export const percent = (share: number): string => `${Math.round(share * 100)}%`;
export const concentration = (v: number, unit: 'ng/l' | 'ng/kg'): string =>
  `${v >= 100 ? count(v) : v.toPrecision(2).replace(/\.0+$|(\.\d*[1-9])0+$/, '$1')}${THIN}${unit}`;
