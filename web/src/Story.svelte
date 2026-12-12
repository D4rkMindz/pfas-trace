<script lang="ts">
  import { fetchStory } from './lib/api';
  import { CHAPTERS, renderParts, type Part, type Story } from './lib/story';
  import Live from './ui/Live.svelte';

  let story = $state<Story>();
  let failed = $state(false);

  $effect(() => {
    const ctl = new AbortController();
    fetchStory(ctl.signal).then((s) => (story = s), () => { if (!ctl.signal.aborted) failed = true; });
    return () => ctl.abort();
  });
  // c7 has no figure when the data names no hotspot; labs and c9 have none.
  const hasFigure = (id: string, s: Story) => id !== 'c9' && id !== 'labs' && (id !== 'c7' || s.hotspot !== null);
  // viewBox sizes from src/pfas_trace/api/figures.py; the wide ones sit under their text.
  const SIZE: Record<string, [number, number]> = { c3: [1200, 434], c5: [896, 450], c6: [820, 380] };
</script>

{#snippet parts(ps: Part[])}{#each ps as x, i (i)}{#if typeof x === 'string'}{x}{:else}<Live value={x.live} />{/if}{/each}{/snippet}

<svelte:head><title>PFAS trace: where France measured PFAS</title></svelte:head>

<a class="skip" href="/map">Skip to the map</a>
<article>
  <header>
    <h1>Where France measured PFAS</h1>
    <p class="lede">Lab measurements of “forever chemicals” in French water, next to the sites that make or use them, and what a model can predict from that.</p>
    <p class="note">Underlined values are computed live from the current data and model.</p>
  </header>

  {#if story}
    {#each CHAPTERS as c (c.id)}
      {@const fig = c.figure?.(story)}
      {@const [w, h] = SIZE[c.id] ?? [600, 600]}
      <section id={c.id} class:wide={c.id in SIZE} aria-labelledby="{c.id}-h">
        <div class="copy">
          <h2 id="{c.id}-h">{c.title}</h2>
          {#if fig}
            <p class="fig"><strong class="num"><Live value={fig.fmt(fig.value)} /></strong> <span>{@render parts(fig.caption)}</span></p>
          {/if}
          <p>{@render parts(renderParts(c, story))}</p>
          {#if c.id === 'c9'}<a class="cta" href="/map">Explore the map</a>{/if}
          {#if c.id === 'c9'}<a href="https://github.com/D4rkMindz/pfas-trace">or check the source</a>{/if}
        </div>
        {#if hasFigure(c.id, story)}
          <!-- Wide figures scroll sideways on phones instead of shrinking their labels below reading size; focusable so keyboards can scroll them. -->
          <!-- svelte-ignore a11y_no_noninteractive_tabindex -->
          <div class="frame" tabindex={c.id in SIZE ? 0 : undefined} role={c.id in SIZE ? 'region' : undefined} aria-label={c.id in SIZE ? `${c.title}, figure` : undefined}>
            <img src="/api/story/{c.id}.svg" alt={c.alt(story)} width={w} height={h} loading={c.id === 'c1' ? 'eager' : 'lazy'} decoding="async" />
          </div>
        {/if}
      </section>
    {/each}
    <footer>
      Levels 3 and 4 start at the EU drinking-water limits: 100 ng/l for the sum of 20 PFAS and 500 ng/l for total PFAS
      (Directive (EU) 2020/2184, in force from 12 January 2026). A lab's PFAS sum can include other compounds. This page
      gives no official health advice. Sources: Forever Pollution Project, CNRS PFAS Data Hub.
    </footer>
  {:else if failed}
    <p role="alert">The story could not be loaded. Reload the page, or <a href="/map">open the map</a>.</p>
    <p><a href="https://github.com/D4rkMindz/pfas-trace">or check the source</a></p>
  {:else}
    <p class="wait" role="status">Loading the story…</p>
  {/if}
</article>

<style>
  :global(*, *::before, *::after) { box-sizing: border-box; }
  :global(body) { margin: 0; background: var(--land); }
  article { max-inline-size: 68rem; margin: 0 auto; padding: var(--s-6) var(--s-5) 5rem; }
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
  .fig span { font-weight: 500; font-size: var(--t-sm); text-transform: uppercase; letter-spacing: 0.04em; color: var(--ink-dim); }
  .frame { overflow-x: auto; border-radius: var(--radius); }
  img { display: block; inline-size: 100%; block-size: auto; max-block-size: 80svh; object-fit: contain; background: #fff; border-radius: var(--radius); }
  .cta { display: inline-flex; align-items: center; min-block-size: 3rem; margin-block-start: var(--s-3); padding: 0 var(--s-5); background: var(--slate); color: var(--on-slate); font: 600 var(--t-lg)/1 var(--font-caption); text-decoration: none; border-radius: var(--radius); box-shadow: var(--shadow-pop); transition: background var(--dur) var(--ease-out); }
  .cta:hover { background: var(--slate-2); }
  a { color: var(--slate); text-underline-offset: 0.2em; }
  .skip { position: absolute; top: var(--s-4); left: var(--s-4); padding: var(--s-2) var(--s-3); background: var(--slate); color: var(--on-slate); font-size: var(--t-sm); border-radius: var(--radius); }
  .skip:not(:focus) { clip-path: inset(50%); width: 1px; height: 1px; overflow: hidden; white-space: nowrap; padding: 0; }
  footer { padding-block-start: var(--s-5); border-top: 1px solid var(--sea); font-size: var(--t-xs); color: var(--ink-dim); max-inline-size: 65ch; }
  .wait { color: var(--ink-dim); }
  @media (max-width: 50rem) {
    article { padding: var(--s-5) var(--s-4) var(--s-6); }
    section { grid-template-columns: minmax(0, 1fr); gap: var(--s-4); padding-block: var(--s-5); }
    .wide img { min-inline-size: 40rem; max-block-size: none; }
  }
</style>
