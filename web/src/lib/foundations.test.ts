import { describe, expect, it } from 'vitest';
import { LEVEL_COLORS, levelOf, type Level, type Thresholds } from './levels';
import { concentration, count, percent } from './format';
import { settled, step } from './spring';

const T: Thresholds = { water: [100, 500], solid: [10, 40] };

function oklabL(hex: string) {
  const [r, g, b] = ([1, 3, 5] as const).map((i) => {
    const c = parseInt(hex.slice(i, i + 2), 16) / 255;
    return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
  }) as [number, number, number];
  const l = Math.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b);
  const m = Math.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b);
  const s = Math.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b);
  return { L: 0.2104542553 * l + 0.793617785 * m - 0.0040720468 * s, Y: 0.2126 * r + 0.7152 * g + 0.0722 * b };
}

describe('levelOf', () => {
  it.each([[0, 1], [0.0001, 2], [99.9, 2], [100, 3], [500, 3], [500.1, 4]])('%d -> %d', (v, lvl) => {
    expect(levelOf(v, 'water', T)).toBe(lvl);
  });
  it('uses the solid thresholds', () => expect(levelOf(20, 'solid', T)).toBe(3));
});

describe('level ramp', () => {
  const land = oklabL('#e3e9ec').Y;
  const lv = ([1, 2, 3, 4] as Level[]).map((l) => oklabL(LEVEL_COLORS[l]));
  it('lightness strictly falls', () => lv.slice(1).forEach((x, i) => expect(x.L).toBeLessThan(lv[i]!.L)));
  it('3:1 on land', () => lv.forEach((x) => expect((land + 0.05) / (x.Y + 0.05)).toBeGreaterThanOrEqual(3)));
});

describe('format', () => {
  it('thin-space thousands', () => expect(count(729000)).toBe('729 000'));
  it('whole percents', () => {
    expect(percent(0.7149, 'en')).toBe('71%');
    expect(percent(0.7149, 'de')).toBe('71\u202f%');
  });
  it('units', () => {
    expect(concentration(1234.4, 'ng/l', 'en')).toBe('1\u202f234\u202fng/l');
    expect(concentration(3.5, 'ng/kg', 'en')).toBe('3.5\u202fng/kg');
    expect(concentration(3.5, 'ng/kg', 'de')).toBe('3,5\u202fng/kg');
  });
});

describe('spring', () => {
  it('converges without overshoot', () => {
    let s = { value: 0, velocity: 0, target: 10 };
    for (let i = 0; i < 400; i++) { s = step(s, 1 / 60); expect(s.value).toBeLessThanOrEqual(10 + 1e-9); }
    expect(settled(s)).toBe(true);
  });
});
