/** The one dynamic import of the map chunk: main.ts mounts it, the story prefetches it, Vite emits one chunk. */
export const loadMap = () => import('../App.svelte');

export const prefersReduced = (): boolean => typeof matchMedia === 'function' && matchMedia('(prefers-reduced-motion: reduce)').matches;
