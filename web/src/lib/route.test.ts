import { describe, expect, it } from 'vitest';
import { route } from './route';

describe('route', () => {
  it('picks the page by path', () => {
    expect(route('/map')).toBe('map');
    expect(route('/method/')).toBe('method');
    expect(route('/privacy')).toBe('privacy');
    expect(route('/imprint')).toBe('imprint');
  });
  it('falls back to the story', () => {
    for (const p of ['/', '', '/nope', '/map/x', '/Method']) expect(route(p)).toBe('story');
  });
});
