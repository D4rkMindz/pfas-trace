<script lang="ts">
  import { fetchStory } from './lib/api';
  import { CHAPTERS, renderParts, type Part, type Story } from './lib/story';
  import { CHAPTERS_DE } from './lib/story.de';
  import { i18n, t } from './lib/i18n.svelte';
  import { animate } from './lib/spring';
  import { loadMap, prefersReduced } from './lib/motion';
  import Live from './ui/Live.svelte';
  import LangToggle from './ui/LangToggle.svelte';
  import SiteFooter from './ui/SiteFooter.svelte';
  import Spinner from './ui/Spinner.svelte';

  let story = $state<Story>();
  let failed = $state(false);
  const chapters = $derived(i18n.lang === 'de' ? CHAPTERS_DE : CHAPTERS);
  const figSuffix = $derived(i18n.lang === 'de' ? '?lang=de' : '');

  $effect(() => {
    const ctl = new AbortController();
    fetchStory(ctl.signal).then((s) => (story = s), () => { if (!ctl.signal.aborted) failed = true; });
    return () => ctl.abort();
  });
  // Prefetch the map chunk once the browser is idle after the story rendered, unless the visitor saves data.
  $effect(() => {
    const net = (navigator as Navigator & { connection?: { saveData?: boolean; effectiveType?: string } }).connection;
    if (!story || net?.saveData || net?.effectiveType?.endsWith('2g')) return;
    const id = setTimeout(() => loadMap().catch(() => {}), 1500);
    return () => clearTimeout(id);
  });
  // Chapters fade in once; JS adds `.pre` so without JS or with reduced motion they are simply visible.
  function reveal(node: HTMLElement) {
    if (prefersReduced() || !('IntersectionObserver' in window)) return;
    node.classList.add('pre');
    const io = new IntersectionObserver(([e]) => { if (e!.isIntersecting) { node.classList.remove('pre'); io.disconnect(); } }, { threshold: 0.15 });
    io.observe(node);
    return { destroy: () => io.disconnect() };
  }
  // The visible figure counts up from 0 when it enters the viewport; `.num` text is aria-hidden, a hidden copy holds the final value.
  function countUp(node: HTMLElement, p: { value: number; fmt: (n: number) => string }) {
    if (prefersReduced() || !('IntersectionObserver' in window)) return;
    const show = (v: number) => (node.textContent = p.fmt(v));
    let stop = () => {};
    show(0);
    const io = new IntersectionObserver(([e]) => { if (e!.isIntersecting) { io.disconnect(); stop = animate(0, p.value, show); } });
    io.observe(node);
    return { destroy: () => { io.disconnect(); stop(); } };
  }
  // c7 has no figure when the data names no hotspot; labs and c9 have none.
  const hasFigure = (id: string, s: Story) => id !== 'c9' && id !== 'labs' && (id !== 'c7' || s.hotspot !== null);
  // viewBox sizes from src/pfas_trace/api/figures.py; the wide ones sit under their text.
  const SIZE: Record<string, [number, number]> = { c3: [1200, 434], c5: [896, 450], c6: [820, 380] };
  import Linked from './ui/Linked.svelte';
</script>

{#snippet parts(ps: Part[])}{#each ps as x, i (i)}{#if typeof x === 'string'}{x}{:else}<Live value={x.live} />{/if}{/each}{/snippet}

<svelte:head><title>{t('story.title')}</title></svelte:head>

<a class="skip" href="/map">{t('story.skip')}</a>
<div class="progress" aria-hidden="true"></div>
<article>
  <header>
    <LangToggle />
    <h1>{t('story.h1')}</h1>
    <p class="lede">{t('story.lede')}</p>
    <p class="note">{t('story.note')}</p>
  </header>

  {#if story}
    {#each chapters as c (c.id)}
      {@const fig = c.figure?.(story)}
      {@const [w, h] = SIZE[c.id] ?? [600, 600]}
      <section use:reveal id={c.id} class:wide={c.id in SIZE} aria-labelledby="{c.id}-h">
        <div class="copy">
          <h2 id="{c.id}-h">{c.title}</h2>
          {#if fig}
            <p class="fig"><strong class="num"><span class="sr"><Live value={fig.fmt(fig.value)} /></span><span aria-hidden="true" use:countUp={fig}>{fig.fmt(fig.value)}</span></strong> <span>{@render parts(fig.caption)}</span></p>
          {/if}
          <p>{@render parts(renderParts(c, story))}</p>
          {#if c.id === 'c9'}<a class="cta" href="/map" onmouseenter={() => loadMap().catch(() => {})} onfocus={() => loadMap().catch(() => {})}>{t('story.cta')}</a>{/if}
          {#if c.id === 'c9'}<a href="https://github.com/D4rkMindz/pfas-trace">{t('story.source')}</a>{/if}
        </div>
        {#if hasFigure(c.id, story)}
          <!-- Wide figures scroll sideways on phones instead of shrinking their labels below reading size; focusable so keyboards can scroll them. -->
          <!-- svelte-ignore a11y_no_noninteractive_tabindex -->
          <div class="frame" tabindex={c.id in SIZE ? 0 : undefined} role={c.id in SIZE ? 'region' : undefined} aria-label={c.id in SIZE ? t('story.figure', { title: c.title }) : undefined}>
            <img src="/api/story/{c.id}.svg{figSuffix}" alt={c.alt(story)} width={w} height={h} loading={c.id === 'c1' ? 'eager' : 'lazy'} decoding="async" />
          </div>
        {/if}
      </section>
    {/each}
    <footer><Linked text={t('story.footer')} /></footer>
    <SiteFooter />
  {:else if failed}
    <p role="alert">{t('story.failed')}<a href="/map">{t('story.openMap')}</a>.</p>
    <p><a href="https://github.com/D4rkMindz/pfas-trace">{t('story.source')}</a></p>
    <SiteFooter />
  {:else}
    <Spinner label={t('story.loading')} />
  {/if}
</article>

<style>
  :global(*, *::before, *::after) { box-sizing: border-box; }
  :global(body) { margin: 0; background: var(--land); }
  article { max-inline-size: 68rem; margin: 0 auto; padding: var(--s-6) var(--s-5) 5rem; }
  header > :global(.lang) { margin-block-end: var(--s-3); }
  header { max-inline-size: 44rem; margin-block-end: var(--s-6); }
  h1 { margin: 0 0 var(--s-3); font: 600 clamp(2.25rem, 1.6rem + 3vw, 4rem)/1 var(--font-caption); letter-spacing: -0.01em; text-wrap: balance; }
  .lede { margin: 0; font-size: var(--t-lg); line-height: 1.35; color: var(--ink-dim); text-wrap: pretty; }
  .note { margin: var(--s-3) 0 0; font-size: var(--t-sm); color: var(--ink-dim); }
  section { display: grid; grid-template-columns: minmax(0, 22rem) minmax(0, 1fr); gap: var(--s-6); align-items: center; padding-block: var(--s-6); border-top: 1px solid var(--sea); }
  section:not(:has(img)), section.wide { grid-template-columns: minmax(0, 1fr); }
  .wide .copy { max-inline-size: 44rem; }
  h2 { margin: 0 0 var(--s-3); font: 600 var(--t-xl)/1.1 var(--font-caption); text-wrap: balance; }
  .copy p { margin: 0 0 var(--s-3); max-inline-size: 65ch; text-wrap: pretty; }
  .fig { display: flex; align-items: baseline; gap: var(--s-2); flex-wrap: wrap; font-family: var(--font-caption); }
  .fig strong { font-weight: 600; font-size: clamp(2.5rem, 2rem + 2vw, 3.5rem); line-height: 1; color: var(--slate); }
  .fig > span { font-weight: 500; font-size: var(--t-sm); text-transform: uppercase; letter-spacing: 0.04em; color: var(--ink-dim); }
  .frame { overflow-x: auto; border-radius: var(--radius); }
  img { display: block; inline-size: 100%; block-size: auto; max-block-size: 80svh; object-fit: contain; background: #fff; border-radius: var(--radius); }
  .cta { display: inline-flex; align-items: center; min-block-size: 3rem; margin-block-start: var(--s-3); padding: 0 var(--s-5); background: var(--slate); color: var(--on-slate); font: 600 var(--t-lg)/1 var(--font-caption); text-decoration: none; border-radius: var(--radius); box-shadow: var(--shadow-pop); transition: background var(--dur) var(--ease-out); }
  .cta:hover { background: var(--slate-2); }
  .skip { position: absolute; top: var(--s-4); left: var(--s-4); padding: var(--s-2) var(--s-3); background: var(--slate); color: var(--on-slate); font-size: var(--t-sm); border-radius: var(--radius); }
  .skip:not(:focus) { clip-path: inset(50%); width: 1px; height: 1px; overflow: hidden; white-space: nowrap; padding: 0; }
  article > :global(.links) { margin-block-start: var(--s-4); }
  footer { padding-block-start: var(--s-5); border-top: 1px solid var(--sea); font-size: var(--t-xs); color: var(--ink-dim); max-inline-size: 65ch; }
  .sr { position: absolute; inline-size: 1px; block-size: 1px; overflow: hidden; clip-path: inset(50%); }
  section { transition: opacity var(--dur) var(--ease-out), translate var(--dur) var(--ease-out); }
  section:global(.pre) { opacity: 0; translate: 0 1.5rem; }
  .progress { display: none; }
  @supports (animation-timeline: scroll()) {
    .progress { display: block; position: fixed; inset: 0 0 auto 0; block-size: 3px; background: var(--slate); transform-origin: 0 50%; z-index: 10; animation: grow linear both; animation-timeline: scroll(root); }
    @keyframes grow { from { transform: scaleX(0); } to { transform: scaleX(1); } }
  }
  @media (prefers-reduced-motion: reduce) { .progress { display: none !important; } section { transition: none; } }
  @media (max-width: 50rem) {
    article { padding: var(--s-5) var(--s-4) var(--s-6); }
    section { grid-template-columns: minmax(0, 1fr); gap: var(--s-4); padding-block: var(--s-5); }
    .wide img { min-inline-size: 40rem; max-block-size: none; }
  }
</style>
