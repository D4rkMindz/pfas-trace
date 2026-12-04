<script lang="ts">
  import { fetchPlace, type Place } from '../lib/api';
  import { concentration } from '../lib/format';
  import type { Level } from '../lib/levels';
  import PlaceRecord from './PlaceRecord.svelte';

  let { id, origin, onclose, groups = {} }: { id: number; origin: { x: number; y: number }; onclose: () => void; groups?: Record<string, string> } = $props();
  let el: HTMLElement | undefined = $state();
  let place = $state<Place>();
  let failed = $state(false);
  let retry = $state(0);

  const samples = $derived((place?.samples ?? []).slice().sort((a, b) => a.date.localeCompare(b.date)));
  const latest = $derived(samples.at(-1));
  const reduce = () => matchMedia('(prefers-reduced-motion: reduce)').matches;

  $effect(() => {
    retry;
    const ctl = new AbortController();
    place = undefined; failed = false;
    fetchPlace(id, ctl.signal).then((p) => (place = p), () => { if (!ctl.signal.aborted) failed = true; });
    return () => ctl.abort();
  });

  $effect(() => { if (place) performance.measure('inspector-open', 'inspector-start'); });

  // FLIP: the card unfolds from the clicked dot and folds back into it; reduced motion skips the transform.
  function move(out: boolean) {
    if (!el || reduce()) return Promise.resolve();
    const r = el.getBoundingClientRect();
    const t = `translate(${origin.x - (r.left + r.width / 2)}px, ${origin.y - (r.top + r.height / 2)}px) scale(0.04)`;
    const frames = [{ transform: t, opacity: 0.2 }, { transform: 'none', opacity: 1 }];
    return el.animate(out ? frames.reverse() : frames, { duration: 260, easing: 'cubic-bezier(0.16, 1, 0.3, 1)', fill: 'both' }).finished;
  }
  $effect(() => { if (el) move(false); el?.focus(); });
  export async function fold() { await move(true); onclose(); }
</script>

<aside bind:this={el} class="card" tabindex="-1" aria-label="Place inspector">
  <button type="button" class="x" onclick={fold}>Close</button>
  {#if failed}
    <p class="msg">The place could not be loaded.</p>
    <button type="button" class="retry" onclick={() => retry++}>Retry</button>
  {:else if !place}
    <p class="msg">Loading place...</p>
  {:else}
    <h2>{place.name}</h2>
    <p class="sub">{place.city}, {place.departement.name} ({place.departement.code})</p>
    {#if latest}
      <PlaceRecord place={place.name} matrix={latest.matrix} value={latest.value} unit={latest.unit} date={latest.date} level={latest.level as Level} nearest={place.nearest} {groups} />
      <p class="pred num">Predicted for this sample: {latest.predicted == null ? 'not available' : concentration(latest.predicted, latest.unit as 'ng/l')}</p>
      <ol class="tl" aria-label="Samples by level, oldest first">
        {#each samples.slice(-60) as s, i (i)}
          <li style="--c: var(--lvl-{s.level})" title="{s.date}, {s.matrix}: level {s.level}"><span class="sr">{s.date} level {s.level}</span></li>
        {/each}
      </ol>
    {:else}
      <p class="msg">No samples recorded for this place.</p>
    {/if}
  {/if}
</aside>

<style>
  .card { position: fixed; right: var(--s-4); top: 20rem; z-index: 6; inline-size: 20rem; max-block-size: calc(100dvh - 25rem); overflow-y: auto; padding: var(--s-4); background: var(--land); color: var(--ink); box-shadow: var(--shadow-pop); border-radius: var(--radius); outline: none; }
  h2 { margin: 0 var(--s-6) 0 0; font: 600 var(--t-lg)/1.15 var(--font-caption); text-transform: uppercase; }
  .sub { margin: var(--s-1) 0 var(--s-4); color: var(--ink-dim); font-size: var(--t-sm); }
  .pred { margin: var(--s-3) 0; font-size: var(--t-sm); }
  .msg { margin: var(--s-5) 0 var(--s-2); }
  .x { position: absolute; top: var(--s-2); right: var(--s-2); padding: var(--s-1) var(--s-2); min-block-size: 1.75rem; background: transparent; border: 1px solid var(--ink-dim); border-radius: var(--radius); cursor: pointer; font-size: var(--t-xs); }
  .retry { padding: var(--s-2) var(--s-4); background: var(--slate); color: var(--on-slate); border: 0; border-radius: var(--radius); cursor: pointer; }
  .x:hover { background: var(--sea); }
  .tl { display: flex; flex-wrap: wrap; gap: 2px; margin: var(--s-3) 0 0; padding: 0; list-style: none; }
  .tl li { inline-size: 0.5rem; block-size: 1rem; background: var(--c); }
  .sr { position: absolute; inline-size: 1px; block-size: 1px; overflow: hidden; clip-path: inset(50%); }
  @media (max-width: 45rem) { .card { inset: auto var(--s-2) 4.25rem var(--s-2); inline-size: auto; max-block-size: 50dvh; } .x { min-block-size: 2.75rem; } }
</style>
