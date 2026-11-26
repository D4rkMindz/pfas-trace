import { describe, expect, it } from 'vitest';
import { CHAPTERS, chapterIndex, lastFullYear, renderText, type Story } from './story';

const band = (n: number, d: number) => ({ samples: n, detection_share: d, median: 1.5 });
const fixture: Story = {
  places: { count: 41234, first_year: 2010, last_year: 2026, samples: 812345 },
  below_detection: 0.71,
  matrices: [{ code: 1, key: 'surface', samples: 500 }, { code: 2, key: 'ground', samples: 300 }, { code: 3, key: 'drinking', samples: 100 }, { code: 4, key: 'soil', samples: 100 }],
  sources: { classes: { producers: 24, users: 310, presumptive: 5120 }, groups: [{ group: 'airport', count: 90 }] },
  distance: { le5: band(900, 0.42), '5_25': band(800, 0.3), '25_50': band(700, 0.25), gt50: band(5000, 0.18) },
  years: [{ year: 2010, samples: 1200, detection_share: 0.1 }, { year: 2024, samples: 90000, detection_share: 0.3 }, { year: 2025, samples: 70000, detection_share: 0.33 }, { year: 2026, samples: 500, detection_share: 0.4 }],
  hotspot: { facility_id: 7, name: 'Chemelot Site', city: 'Pierre-Bénite', lon: 4.8, lat: 45.7, median: 1840, samples: 64 },
  model: { r2: 0.43, rmse: 0.9, typical_factor: 2.46, level_mismatch_share: 0.31 },
  departements: [{ code: '01', samples: 120, shares: [0.5, 0.3, 0.1, 0.1], level: 4 }],
  guards: { near_higher: true, detection_rising: true },
};

const BAD = /—|undefined|NaN/;
describe('story chapters', () => {
  for (const near of [true, false]) for (const rising of [true, false]) {
    const s: Story = { ...fixture, guards: { near_higher: near, detection_rising: rising } };
    it(`renders every template (near=${near}, rising=${rising})`, () => {
      for (const c of CHAPTERS) {
        const strings = [renderText(c, s), c.alt(s)];
        const f = c.figure?.(s);
        if (f) strings.push(f.fmt(f.value), f.caption);
        for (const t of strings) expect(t, c.id).not.toMatch(BAD);
        expect(renderText(c, s).length).toBeGreaterThan(10);
      }
    });
  }
  it('renders the no-hotspot fallback', () => {
    const c = CHAPTERS[6]!;
    expect(renderText(c, { ...fixture, hotspot: null })).not.toMatch(BAD);
  });
  it('picks the guard variants', () => {
    expect(renderText(CHAPTERS[4]!, fixture)).toContain('drops to 18%');
    expect(renderText(CHAPTERS[4]!, { ...fixture, guards: { ...fixture.guards, near_higher: false } })).not.toContain('drops');
    expect(renderText(CHAPTERS[5]!, fixture)).toContain('10% detected in 2010, 33% in 2025');
    expect(renderText(CHAPTERS[5]!, { ...fixture, guards: { ...fixture.guards, detection_rising: false } })).toContain('went from 10% to 33%');
  });
  it('finds the last full year and parses hashes', () => {
    expect(lastFullYear(fixture, 2026)).toBe(2025);
    expect(lastFullYear(fixture, 2027)).toBe(2026);
    expect(chapterIndex('#c3')).toBe(2);
    expect(chapterIndex('#map')).toBe(-1);
  });
});
