<script lang="ts">
  import type { Facility } from '../lib/api';
  import type { Level } from '../lib/levels';
  import { i18n, named, t, type Key } from '../lib/i18n.svelte';
  import { concentration } from '../lib/format';

  // The label grid shared by both cards: place, matrix, value + unit, date.
  let { place, matrix, value, unit, date, level, nearest = [], groups = {} }: {
    place: string; matrix: string; value: number; unit: string; date: string; level: Level; nearest?: Facility[]; groups?: Record<string, string>;
  } = $props();
</script>

<dl class="grid" style="--c: var(--lvl-{level})">
  <dt>{t('rec.place')}</dt><dd>{place}</dd>
  <dt>{t('rec.matrix')}</dt><dd>{named(matrix)}</dd>
  <dt>{t('rec.value')}</dt><dd class="num"><span class="lvl" title={t(`level.${level}` as Key)}>{level}</span> {level === 1 ? t('rec.below') : concentration(value, unit as 'ng/l', i18n.lang)}</dd>
  <dt>{t('rec.date')}</dt><dd class="num">{date}</dd>
</dl>
{#if nearest.length}
  <h3>{t('rec.nearest')}</h3>
  <ol class="near">
    {#each nearest as f (f.facility_id)}
      <li><span>{f.name}<small>{[f.city, groups[f.source_group] ?? f.source_group].filter(Boolean).join(', ')}</small></span><span class="num">{f.distance_km.toFixed(1)} km</span></li>
    {/each}
  </ol>
{/if}

<style>
  .grid { display: grid; grid-template-columns: auto 1fr; gap: var(--s-1) var(--s-3); margin: 0; font-size: var(--t-sm); }
  dt { color: var(--ink-dim); }
  dd { margin: 0; font-weight: 600; }
  .lvl { display: inline-grid; place-items: center; inline-size: 1.25rem; block-size: 1.25rem; background: var(--c); color: #fff; font-size: var(--t-xs); border-radius: var(--radius); }
  h3 { margin: var(--s-4) 0 var(--s-1); font: 600 var(--t-xs)/1.2 var(--font-ui); color: var(--ink-dim); }
  .near { margin: 0; padding: 0; list-style: none; display: grid; gap: var(--s-1); font-size: var(--t-sm); }
  .near li { display: flex; justify-content: space-between; gap: var(--s-3); }
  .near small { display: block; color: var(--ink-dim); font-size: var(--t-xs); }
</style>
