import './styles/tokens.css';
import { mount } from 'svelte';
import Story from './Story.svelte';

// Old links to the free map used the hash.
if (location.pathname === '/' && location.hash === '#map') location.replace('/map');
const target = document.getElementById('app')!;
// The story page never downloads MapLibre, deck.gl or the Arrow data.
if (location.pathname.replace(/\/$/, '') === '/map') import('./App.svelte').then((m) => mount(m.default, { target }));
else mount(Story, { target });
