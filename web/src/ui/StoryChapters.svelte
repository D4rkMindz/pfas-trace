<script lang="ts">
  import { percent } from '../lib/format';
  import { CHAPTERS, type Story } from '../lib/story';

  let { story, active = $bindable(0), left = null, onactive }: { story: Story; active?: number; left?: number | null; onactive?: (i: number) => void } = $props();
  let root: HTMLElement;
  const reduce = () => matchMedia('(prefers-reduced-motion: reduce)').matches;
  const max = $derived(Math.max(...[story.distance.le5, story.distance['5_25'], story.distance['25_50'], story.distance.gt50].map((b) => b.detection_share), 0.01));
  const bands = $derived([
    ['Up to 5 km', story.distance.le5], ['5 to 25 km', story.distance['5_25']], ['25 to 50 km', story.distance['25_50']], ['Beyond 50 km', story.distance.gt50],
  ] as const);

  export function go(i: number) {
    const el = root?.children[Math.max(0, Math.min(CHAPTERS.length - 1, i))];
    el?.scrollIntoView({ behavior: reduce() ? 'auto' : 'smooth', block: 'start' });
  }

  $effect(() => {
    const io = new IntersectionObserver((es) => {
      for (const e of es) if (e.isIntersecting) { active = Number((e.target as HTMLElement).dataset.i); onactive?.(active); }
    }, { rootMargin: '-50% 0px -50% 0px' });
    for (const el of root.children) io.observe(el);
    return () => io.disconnect();
  });

  function key(e: KeyboardEvent) {
    const t = e.target as HTMLElement;
    if (t.closest('input, select, textarea, [role="application"]') || e.altKey || e.ctrlKey || e.metaKey) return;
    const d = e.key === 'ArrowDown' || e.key === 'PageDown' ? 1 : e.key === 'ArrowUp' || e.key === 'PageUp' ? -1 : 0;
    if (!d) return;
    e.preventDefault();
    go(active + d);
  }
</script>

<svelte:window onkeydown={key} />

<main bind:this={root}>
  {#each CHAPTERS as c, i (c.id)}
    <section id={c.id} data-i={i} class:on={i === active} aria-labelledby="{c.id}-h">
      <h2 id="{c.id}-h" class="sr">{c.title}</h2>
      <p class="sr">{c.alt(story)}</p>
      {#if left === i && i !== active}<span class="flag">You stopped here last time</span>{/if}
      {#if c.id === 'c5'}
        <figure class="bars" aria-hidden="true">
          <figcaption>Samples with PFAS detected, by distance</figcaption>
          {#each bands as [label, b] (label)}
            <div class="row"><span>{label}</span><i style="inline-size:{(b.detection_share / max) * 100}%"></i><b class="num">{percent(b.detection_share)}</b></div>
          {/each}
        </figure>
      {/if}
    </section>
  {/each}
</main>

<style>
  main { position: relative; z-index: 1; }
  section { min-block-size: 100svh; position: relative; }
  .sr { position: absolute; inline-size: 1px; block-size: 1px; overflow: hidden; clip-path: inset(50%); margin: 0; }
  .flag { position: absolute; top: 5rem; left: var(--s-4); padding: var(--s-1) var(--s-3); background: var(--land); color: var(--ink); font: 600 var(--t-xs)/1.4 var(--font-caption); text-transform: uppercase; letter-spacing: 0.04em; border-radius: var(--radius); box-shadow: var(--shadow-pop); }
  .bars { position: absolute; top: 5rem; left: var(--s-4); margin: 0; inline-size: min(20rem, calc(100vw - 2 * var(--s-4))); padding: var(--s-3); background: var(--land); color: var(--ink); border-radius: var(--radius); box-shadow: var(--shadow-pop); font-size: var(--t-sm); opacity: 0; transform: translateY(var(--s-3)); transition: opacity var(--dur) var(--ease-out), transform var(--dur) var(--ease-out); }
  .on .bars { opacity: 1; transform: none; }
  figcaption { margin-block-end: var(--s-2); color: var(--ink-dim); font-size: var(--t-xs); }
  .row { display: grid; grid-template-columns: 6.5rem 1fr 2.5rem; align-items: center; gap: var(--s-2); margin-block-start: var(--s-1); }
  .row i { block-size: 0.75rem; background: var(--slate); transition: inline-size 600ms var(--ease-out); }
  .row b { text-align: right; font-weight: 600; }
  @media (max-width: 40rem) { .bars { top: 9rem; left: var(--s-2); inline-size: calc(100vw - 2 * var(--s-2)); } .row { grid-template-columns: 6rem 1fr 2.75rem; } }
  @media (prefers-reduced-motion: reduce) { .bars, .row i { transition: none; transform: none; } }
</style>
