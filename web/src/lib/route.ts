export type Route = 'map' | 'method' | 'privacy' | 'imprint' | 'story';

/** The page for a pathname; a trailing slash is ignored and anything unknown is the story. */
export function route(pathname: string): Route {
  const p = pathname.replace(/\/$/, '');
  return p === '/map' || p === '/method' || p === '/privacy' || p === '/imprint' ? (p.slice(1) as Route) : 'story';
}
