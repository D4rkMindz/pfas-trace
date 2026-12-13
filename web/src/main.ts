import './styles/tokens.css';
import { mount } from 'svelte';
import { route } from './lib/route';
import { loadMap } from './lib/motion';
import Story from './Story.svelte';

// Old links to the free map used the hash.
if (location.pathname === '/' && location.hash === '#map') location.replace('/map');
const target = document.getElementById('app')!;
if (import.meta.env.VITE_GA_ID) import('./ui/ConsentBar.svelte').then((m) => mount(m.default, { target: document.body }));
const r = route(location.pathname);
// The story page never downloads MapLibre, deck.gl or the Arrow data.
if (r === 'map') loadMap().then((m) => mount(m.default, { target }));
else if (r === 'story') mount(Story, { target });
else {
  const content = { method: () => import('./pages/Method.svelte'), privacy: () => import('./pages/Privacy.svelte'), imprint: () => import('./pages/Imprint.svelte') }[r];
  const title = { method: 'page.method', privacy: 'page.privacy', imprint: 'page.imprint' }[r] as 'page.method' | 'page.privacy' | 'page.imprint';
  Promise.all([import('./pages/Page.svelte'), content()]).then(([p, c]) => mount(p.default, { target, props: { content: c.default, title } }));
}
