<script lang="ts">
  import { t } from '../lib/i18n.svelte';
  let { first, last, from = $bindable(first), to = $bindable(last) }: { first: number; last: number; from?: number; to?: number } = $props();
  const years = $derived(Array.from({ length: last - first + 1 }, (_, i) => first + i));
  const pct = (y: number) => ((y - first) / Math.max(last - first, 1)) * 100;
  const setFrom = (e: Event) => (from = Math.min(+(e.target as HTMLInputElement).value, to));
  const setTo = (e: Event) => (to = Math.max(+(e.target as HTMLInputElement).value, from));
</script>

<div class="ruler" role="group" aria-label={t('years.group')}>
  <div class="track">
    <div class="sel" style="left:{pct(from)}%; right:{100 - pct(to)}%"></div>
    {#each years as y (y)}
      <span class="tick" class:in={y >= from && y <= to} class:lab={(y - first) % 2 === 0 || y === last} style="left:{pct(y)}%"><i></i><em class="num">{y}</em></span>
    {/each}
    <input type="range" min={first} max={last} step="1" value={from} oninput={setFrom} aria-label={t('years.from')} />
    <input type="range" min={first} max={last} step="1" value={to} oninput={setTo} aria-label={t('years.to')} />
  </div>
  <output class="num" aria-live="polite">{from === to ? from : t('years.range', { from, to })}</output>
</div>

<style>
  .ruler { position: fixed; inset: auto 0 0 0; z-index: 5; display: flex; align-items: center; gap: var(--s-4); block-size: 3.25rem; padding: 0 var(--s-5); background: var(--slate); color: var(--on-slate); }
  .track { position: relative; flex: 1; block-size: 1.25rem; margin-block-end: 1rem; margin-inline: 0.75rem; }
  .sel { position: absolute; top: 0; bottom: 0; background: oklch(1 0 0 / 0.14); border-block: 2px solid var(--on-slate); }
  .tick { position: absolute; top: 0; bottom: 0; inline-size: 0; pointer-events: none; }
  .tick i { position: absolute; left: 0; top: 0; block-size: 0.5rem; border-left: 1px solid var(--on-slate-dim); }
  .tick.in i { border-color: var(--on-slate); block-size: 0.75rem; }
  .tick em { position: absolute; left: 0; top: calc(100% + 0.25rem); transform: translateX(-50%); font: 500 var(--t-xs)/1 var(--font-caption); letter-spacing: 0.03em; color: var(--on-slate-dim); display: none; }
  .tick.lab em { display: block; }
  .tick:first-of-type em { transform: none; }
  .tick:last-of-type em { transform: translateX(-100%); }
  .tick.in em { color: var(--on-slate); }
  output { font: 600 var(--t-lg)/1 var(--font-caption); min-inline-size: 6.5rem; text-align: right; }
  input { position: absolute; inset: -0.125rem -0.75rem; block-size: 1.5rem; inline-size: calc(100% + 1.5rem); margin: 0; background: none; pointer-events: none; appearance: none; }
  input::-webkit-slider-runnable-track { background: none; }
  input::-moz-range-track { background: none; }
  input::-webkit-slider-thumb { appearance: none; pointer-events: auto; cursor: ew-resize; inline-size: 1.5rem; block-size: 1.25rem; background: var(--on-slate); clip-path: polygon(40% 0, 60% 0, 60% 100%, 40% 100%); border: 0; }
  input::-moz-range-thumb { pointer-events: auto; cursor: ew-resize; inline-size: 1.5rem; block-size: 1.25rem; background: var(--on-slate); border: 0; border-radius: 0; clip-path: polygon(40% 0, 60% 0, 60% 100%, 40% 100%); }
  input:focus-visible { outline: none; }
  input:focus-visible::-webkit-slider-thumb { background: var(--focus); clip-path: none; border-radius: 2px; inline-size: 0.5rem; }
  input:focus-visible::-moz-range-thumb { background: var(--focus); clip-path: none; border-radius: 2px; inline-size: 0.5rem; }
  @media (pointer: coarse) { input::-webkit-slider-thumb { inline-size: 2.75rem; } input::-moz-range-thumb { inline-size: 2.75rem; } }
  @media (max-width: 40rem) { .ruler { padding: 0 var(--s-3); gap: var(--s-2); } output { min-inline-size: 4.5rem; font-size: var(--t-md); } .tick.lab:not(:nth-child(4n+2)) em { display: none; } }
</style>
