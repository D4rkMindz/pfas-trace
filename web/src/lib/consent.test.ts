import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

function browser(stored: Record<string, string> = {}) {
  const scripts: { src: string }[] = [];
  vi.stubGlobal('localStorage', { getItem: (k: string) => stored[k] ?? null, setItem: (k: string, v: string) => { stored[k] = v; } });
  vi.stubGlobal('document', { createElement: () => ({}), head: { append: (s: { src: string }) => scripts.push(s) } });
  vi.stubGlobal('window', {});
  return { stored, scripts };
}

describe('consent', () => {
  beforeEach(() => { vi.resetModules(); vi.stubEnv('VITE_GA_ID', 'G-TEST'); });
  afterEach(() => { vi.unstubAllGlobals(); vi.unstubAllEnvs(); });

  it('asks first and loads gtag.js only after accept', async () => {
    const b = browser();
    const c = await import('./consent.svelte');
    expect(c.consent.state).toBe('unknown');
    expect(b.scripts).toHaveLength(0);
    c.grant();
    expect(b.stored.consent).toBe('granted');
    expect(b.scripts.map((s) => s.src)).toEqual(['https://www.googletagmanager.com/gtag/js?id=G-TEST']);
  });

  it('loads nothing after decline, and nothing without an ID', async () => {
    const b = browser();
    (await import('./consent.svelte')).deny();
    expect(b.stored.consent).toBe('denied');
    expect(b.scripts).toHaveLength(0);
    vi.resetModules();
    vi.stubEnv('VITE_GA_ID', '');
    const accepted = browser({ consent: 'granted' });
    const c = await import('./consent.svelte');
    expect(c.consent.state).toBe('denied');
    expect(accepted.scripts).toHaveLength(0);
  });

  it('starts at once for a returning visitor who accepted', async () => {
    const b = browser({ consent: 'granted' });
    await import('./consent.svelte');
    expect(b.scripts).toHaveLength(1);
  });
});
