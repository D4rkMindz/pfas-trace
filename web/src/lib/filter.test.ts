import { expect, it } from 'vitest';
import { latestPerLocation, type SampleColumns } from '../workers/filter';

it('latest sample per location, under 30 ms for 40,000 samples', () => {
  const nLoc = 2000, per = 20, n = nLoc * per;
  const s: SampleColumns = { location: new Uint32Array(n), day: new Int32Array(n), matrix: new Uint8Array(n), value: new Float32Array(n), predicted: new Float32Array(n) };
  const base = Date.UTC(2010, 0, 1) / 86400000;
  for (let i = 0; i < n; i++) {
    s.location[i] = Math.floor(i / per); s.day[i] = base + (i % per) * 250; s.matrix[i] = i % 3; s.value[i] = i % 7; s.predicted[i] = 1;
  }
  const f = { matrices: [0, 1], yearFrom: 2010, yearTo: 2020, colourMode: 'measured' as const };
  latestPerLocation(s, nLoc, f);
  const t = performance.now();
  const r = latestPerLocation(s, nLoc, f);
  expect(performance.now() - t).toBeLessThan(30);
  // brute force check on a few locations
  for (const l of [0, 7, 1999]) {
    let best = -1;
    for (let i = l * per; i < (l + 1) * per; i++) {
      const y = new Date(s.day[i]! * 86400000).getUTCFullYear();
      if (f.matrices.includes(s.matrix[i]!) && y <= 2020) best = i;
    }
    expect(r.latest[l]).toBe(s.day[best]);
    expect(r.value[l]).toBe(s.value[best]);
  }
});

it('error mode and empty filter', () => {
  const s: SampleColumns = { location: Uint32Array.of(0), day: Int32Array.of(15000), matrix: Uint8Array.of(0), value: Float32Array.of(3), predicted: Float32Array.of(1) };
  const r = latestPerLocation(s, 2, { matrices: [0], yearFrom: 2000, yearTo: 2030, colourMode: 'error' });
  expect(r.colour[0]).toBeCloseTo(Math.log1p(3) - Math.log1p(1));
  expect(r.has[1]).toBe(0);
  expect(latestPerLocation(s, 2, { matrices: [5], yearFrom: 2000, yearTo: 2030, colourMode: 'measured' }).has[0]).toBe(0);
});
