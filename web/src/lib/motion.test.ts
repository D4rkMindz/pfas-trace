import { afterEach, expect, it, vi } from 'vitest';
import { prefersReduced } from './motion';

afterEach(() => vi.unstubAllGlobals());

it('reads the reduced-motion media query', () => {
  vi.stubGlobal('matchMedia', () => ({ matches: true }));
  expect(prefersReduced()).toBe(true);
  vi.stubGlobal('matchMedia', () => ({ matches: false }));
  expect(prefersReduced()).toBe(false);
});

it('is false without matchMedia', () => {
  vi.stubGlobal('matchMedia', undefined);
  expect(prefersReduced()).toBe(false);
});
