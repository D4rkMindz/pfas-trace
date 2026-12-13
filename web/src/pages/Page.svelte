<script lang="ts">
  import type { Component } from 'svelte';
  import SiteFooter from '../ui/SiteFooter.svelte';
  import { t, type Key } from '../lib/i18n.svelte';
  let { content, title }: { content: Component; title: Key } = $props();
  const Content = $derived(content);
</script>

<svelte:head><title>{t('page.title', { title: t(title) })}</title></svelte:head>
<a class="skip" href="#main">{t('page.skip')}</a>
<main id="main">
  <p class="back"><a href="/">PFAS trace</a></p>
  <Content />
  <footer><SiteFooter /></footer>
</main>

<style>
  :global(*, *::before, *::after) { box-sizing: border-box; }
  :global(body) { margin: 0; background: var(--land); color: var(--ink); font-family: var(--font-ui); }
  main { max-inline-size: 46rem; margin: 0 auto; padding: var(--s-6) var(--s-5) 5rem; line-height: 1.5; }
  .back { margin: 0 0 var(--s-5); font: 600 var(--t-lg)/1 var(--font-caption); }
  main :global(h1) { margin: 0 0 var(--s-3); font: 600 clamp(2.25rem, 1.6rem + 3vw, 3.5rem)/1 var(--font-caption); text-wrap: balance; }
  main :global(h2) { margin: var(--s-6) 0 var(--s-3); font: 600 var(--t-xl)/1.1 var(--font-caption); text-wrap: balance; }
  main :global(p), main :global(li) { max-inline-size: 65ch; text-wrap: pretty; }
  main :global(.lede) { font-size: var(--t-lg); line-height: 1.35; color: var(--ink-dim); }
  main :global(table) { border-collapse: collapse; margin-block: var(--s-3); }
  main :global(th), main :global(td) { text-align: start; padding: var(--s-1) var(--s-4) var(--s-1) 0; border-bottom: 1px solid var(--sea); }
  a { color: var(--slate); text-underline-offset: 0.2em; }
  a:focus-visible { outline: 2px solid var(--focus); outline-offset: 2px; }
  .skip { position: absolute; top: var(--s-4); left: var(--s-4); padding: var(--s-2) var(--s-3); background: var(--slate); color: var(--on-slate); font-size: var(--t-sm); border-radius: var(--radius); }
  .skip:not(:focus) { clip-path: inset(50%); width: 1px; height: 1px; overflow: hidden; white-space: nowrap; padding: 0; }
  footer { margin-block-start: var(--s-6); padding-block-start: var(--s-5); border-top: 1px solid var(--sea); }
  @media (max-width: 50rem) { main { padding: var(--s-5) var(--s-4) var(--s-6); } }
</style>
