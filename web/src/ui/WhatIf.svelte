<script lang="ts">
  import { fetchPredict, predictFailure, predictView } from '../lib/api';
  import { concentration as conc, percent as pct } from '../lib/format';
  import { i18n, named, t } from '../lib/i18n.svelte';
  import type { Level } from '../lib/levels';
  import { animate } from '../lib/spring';
  import { reportUrl } from '../lib/report';
  import PlaceRecord from './PlaceRecord.svelte';
  import Spinner from './Spinner.svelte';

  const concentration = (v: number, unit: 'ng/l' | 'ng/kg') => conc(v, unit, i18n.lang);
  const percent = (v: number) => pct(v, i18n.lang);
  let { lon, lat, matrix, year, onclose, groups = {} }: { lon: number; lat: number; matrix: string; year: number; onclose: () => void; groups?: Record<string, string> } = $props();
  let view = $state<ReturnType<typeof predictView>>();
  let fail = $state<ReturnType<typeof predictFailure>>();
  let retry = $state(0);
  let shown = $state(0);
  let last = 0;

  // A new point aborts the previous request; the pending ring is already on the map.
  $effect(() => {
    retry;
    const ctl = new AbortController();
    view = undefined; fail = undefined;
    fetchPredict({ lat, lon, matrix, year }, ctl.signal).then((p) => (view = predictView(p)), (e) => { if (!ctl.signal.aborted) fail = predictFailure(e); });
    return () => ctl.abort();
  });
  $effect(() => {
    if (!view) return;
    const to = view.value, from = last;
    last = to;
    if (matchMedia('(prefers-reduced-motion: reduce)').matches) { shown = to; return; }
    return animate(from, to, (v) => (shown = v));
  });
</script>

<aside class="card" aria-label={t('whatif.label')} aria-live="polite">
  <button type="button" class="x" onclick={onclose}>{t('card.close')}</button>
  <h2>{t('whatif.h')}</h2>
  {#if fail}
    <p class="msg">{fail.message}</p>
    {#if fail.kind === 'failed'}<button type="button" class="retry" onclick={() => retry++}>{t('card.retry')}</button>{/if}
  {:else if !view}
    <Spinner label={t('whatif.loading', { matrix: named(matrix), year })} />
  {:else}
    <PlaceRecord place="{lat.toFixed(3)}, {lon.toFixed(3)}" {matrix} value={shown} unit={view.unit} date={t('whatif.date', { year })} level={view.level as Level} nearest={view.nearest} {groups} />
    <dl class="more num">
      <dt>{t('whatif.interval')}</dt><dd>{t('whatif.to', { low: concentration(view.low, view.unit), high: concentration(view.high, view.unit) })}</dd>
      {#if view.detection != null}<dt>{t('whatif.detection')}</dt><dd>{percent(view.detection)}</dd>{/if}
    </dl>
    <a class="report" href={reportUrl({ lat, lon, matrix, year, value: concentration(view.value, view.unit), low: concentration(view.low, view.unit), high: concentration(view.high, view.unit), version: view.version })} target="_blank" rel="noopener noreferrer">{t('whatif.report')}</a>
    {#if view.attention.length}
      <h3>{t('whatif.looked')}</h3>
      <ul class="att">
        {#each view.attention as a (a.name)}
          <li><span>{a.name}</span><i style="inline-size: {Math.max(2, a.share * 100)}%" aria-hidden="true"></i><span class="num">{percent(a.share)}</span></li>
        {/each}
      </ul>
    {/if}
  {/if}
</aside>

<style>
  .card { position: fixed; right: var(--s-4); top: 20rem; z-index: 6; inline-size: 20rem; max-block-size: calc(100dvh - 25rem); overflow-y: auto; padding: var(--s-4); background: var(--land); color: var(--ink); box-shadow: var(--shadow-pop); border-radius: var(--radius); }
  h2 { margin: 0 5rem var(--s-3) 0; font: 600 var(--t-lg)/1.15 var(--font-caption); text-transform: uppercase; }
  h3 { margin: var(--s-4) 0 var(--s-1); font: 600 var(--t-xs)/1.2 var(--font-ui); color: var(--ink-dim); }
  .msg { margin: 0 0 var(--s-2); }
  .more { display: grid; grid-template-columns: auto 1fr; gap: var(--s-1) var(--s-3); margin: var(--s-3) 0 0; font-size: var(--t-sm); }
  .more dt { color: var(--ink-dim); } .more dd { margin: 0; font-weight: 600; }
  .att { margin: 0; padding: 0; list-style: none; display: grid; gap: var(--s-1); font-size: var(--t-xs); }
  .att li { display: grid; grid-template-columns: 7rem 1fr 2.5rem; align-items: center; gap: var(--s-2); }
  .att li span:first-child { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .att i { display: block; block-size: 0.5rem; background: var(--slate); }
  .att .num { text-align: right; }
  .report { display: inline-block; margin-top: var(--s-3); font-size: var(--t-sm); color: var(--ink); }
  .x { position: absolute; top: var(--s-2); right: var(--s-2); padding: var(--s-1) var(--s-2); min-block-size: 1.75rem; background: transparent; border: 1px solid var(--ink-dim); border-radius: var(--radius); cursor: pointer; font-size: var(--t-xs); }
  .x:hover { background: var(--sea); }
  .retry { padding: var(--s-2) var(--s-4); background: var(--slate); color: var(--on-slate); border: 0; border-radius: var(--radius); cursor: pointer; }
  @media (max-width: 45rem) { .card { inset: auto var(--s-2) 4.25rem var(--s-2); inline-size: auto; max-block-size: 50dvh; } .x { min-block-size: 2.75rem; } }
</style>
