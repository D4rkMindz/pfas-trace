import { expect, test } from 'vitest';
import { reportUrl } from './report';

test('prefills title and body with rounded coordinates and the model version', () => {
  const u = new URL(reportUrl({ lat: 48.85661, lon: 2.35222, matrix: 'Water', year: 2025, value: '12 ng/l', low: '3 ng/l', high: '40 ng/l', version: 'v6' }));
  expect(u.origin + u.pathname).toBe('https://github.com/D4rkMindz/pfas-trace/issues/new');
  expect(u.searchParams.get('title')).toContain('48.857, 2.352');
  const b = u.searchParams.get('body')!;
  expect(b).toContain('Model version: v6');
  expect(b).toContain('Year: 2025');
  expect(b).not.toContain('48.85661');
});
