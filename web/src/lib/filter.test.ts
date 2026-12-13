import { expect, it } from 'vitest';
import { latestPerLocation, type SampleColumns } from '../workers/filter';

it('latest sample per location, under 30 ms for 40,000 samples', () => {
  const nLoc = 2000, per = 20, n = nLoc * per;
  const s: SampleColumns = { location: new Uint32Array(n), day: new Int32Array(n), matrix: new Uint8Array(n), value: new Float32Array(n), predicted: new Float32Array(n), absent: new Uint8Array(n) };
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
  const s: SampleColumns = { location: Uint32Array.of(0), day: Int32Array.of(15000), matrix: Uint8Array.of(0), value: Float32Array.of(3), predicted: Float32Array.of(1), absent: Uint8Array.of(1) };
  const r = latestPerLocation(s, 2, { matrices: [0], yearFrom: 2000, yearTo: 2030, colourMode: 'error' });
  expect(r.colour[0]).toBeCloseTo(Math.log1p(3) - Math.log1p(1)); // the error keeps the raw prediction
  expect(latestPerLocation(s, 2, { matrices: [0], yearFrom: 2000, yearTo: 2030, colourMode: 'predicted' }).colour[0]).toBe(0);
  expect(r.has[1]).toBe(0);
  expect(latestPerLocation(s, 2, { matrices: [5], yearFrom: 2000, yearTo: 2030, colourMode: 'measured' }).has[0]).toBe(0);
});

it('split bits cover every sample in the filter, not only the latest', () => {
  const s: SampleColumns = { location: Uint32Array.of(0, 0, 0, 1), day: Int32Array.of(15000, 15001, 15002, 15000), matrix: Uint8Array.of(0, 0, 1, 0), value: new Float32Array(4), predicted: new Float32Array(4), absent: new Uint8Array(4) };
  const f = { matrices: [0], yearFrom: 2000, yearTo: 2030, colourMode: 'measured' as const };
  const r = latestPerLocation(s, 3, f, Uint8Array.of(0, 2, 1, 1));
  expect([...r.splits]).toEqual([0b101, 0b010, 0]); // location 0: train + test, its validation sample is another matrix
  expect([...latestPerLocation(s, 3, f).splits]).toEqual([0, 0, 0]);
});
