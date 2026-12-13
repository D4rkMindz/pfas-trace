<script lang="ts">
  import { t, type Key } from '../lib/i18n.svelte';
  import type { Level, UnitGroup } from '../lib/levels';
  import { facilityIconSvg } from '../map/layers';

  let { cutoffs, unit = 'ng/l', group = 'water', sites = false }: { cutoffs: [number, number]; unit?: string; group?: UnitGroup; sites?: boolean } = $props();
  let open = $state(false);
  const [a, b] = $derived(cutoffs);
  const ranges: Record<Level, string> = $derived({ 1: t('legend.notMeasurable'), 2: `< ${a}`, 3: t('legend.range', { a, b }), 4: `> ${b}` });
  const levels: Level[] = [1, 2, 3, 4];
  const classes = [0, 1, 2] as const;
  import Linked from './Linked.svelte';
</script>

<aside class="legend" aria-label={t('legend.label')}>
  <ol>
    {#each levels as l (l)}
      <li style="--c: var(--lvl-{l})">
        <span class="sw num" aria-hidden="true">{l}</span>
        <span class="txt"><b>{t(`level.${l}` as Key)}</b><span class="num">{ranges[l]}</span></span>
      </li>
    {/each}
    <li class="none">
      <span class="sw" aria-hidden="true"></span>
      <span class="txt"><b>{t('legend.noData')}</b></span>
    </li>
  </ol>
  {#if sites}
    <ul class="sites" aria-label={t('legend.sites')}>
      {#each classes as i (i)}<li><span class="ico">{@html facilityIconSvg(i)}</span>{t(`legend.site.${i}` as Key)}</li>{/each}
    </ul>
  {/if}
  <div class="foot">
    <span>{unit}{group === 'solid' ? t('legend.quartiles') : ''}</span>
    <button type="button" aria-expanded={open} aria-controls="legend-note" aria-label={t('legend.about')} onclick={() => (open = !open)}>i</button>
  </div>
  {#if open}
    <p id="legend-note" class="note"><Linked text={t('legend.note')} /></p>
  {/if}
</aside>

<style>
  .legend { position: fixed; top: var(--s-4); right: var(--s-4); z-index: 5; width: 12.5rem; background: var(--land); box-shadow: var(--shadow-pop); border-radius: var(--radius); padding: var(--s-3); font-size: var(--t-xs); }
  ol { list-style: none; margin: 0; padding: 0; display: grid; gap: var(--s-1); }
  li { display: flex; align-items: center; gap: var(--s-2); }
  .sw { display: grid; place-items: center; inline-size: 1.5rem; block-size: 1.5rem; flex: none; background: var(--c); color: #fff; font: 600 var(--t-sm)/1 var(--font-caption); border-radius: 1px; }
  .sites { list-style: none; margin: var(--s-2) 0 0; padding: var(--s-2) 0 0; border-top: 1px solid var(--sea); display: grid; gap: var(--s-1); }
  .ico { display: grid; inline-size: 1.125rem; block-size: 1.125rem; flex: none; }
  .ico :global(svg) { inline-size: 100%; block-size: 100%; }
  .none .sw { background: rgb(200 206 212); }
  .txt { display: flex; justify-content: space-between; flex: 1; gap: var(--s-2); }
  .txt b { font-weight: 600; }
  .txt span { color: var(--ink-dim); }
  .foot { display: flex; justify-content: space-between; align-items: center; margin-top: var(--s-2); padding-top: var(--s-2); border-top: 1px solid var(--sea); color: var(--ink-dim); }
  button { inline-size: 1.5rem; block-size: 1.5rem; touch-action: manipulation; border: 1px solid var(--ink-dim); background: transparent; border-radius: 50%; font: italic 600 var(--t-sm)/1 var(--font-ui); cursor: pointer; transition: background var(--dur) var(--ease-out), color var(--dur) var(--ease-out); }
  button:hover, button[aria-expanded='true'] { background: var(--slate); color: var(--on-slate); }
  .note { margin: var(--s-2) 0 0; line-height: 1.5; color: var(--ink); max-inline-size: 36ch; }
  @media (max-width: 40rem) {
    /* below the Back and Controls buttons (App.svelte .back, Controls.svelte .open), which it covered */
    .legend { inline-size: auto; padding: var(--s-2); top: 6.75rem; right: var(--s-2); }
    ol { grid-template-columns: auto auto; column-gap: var(--s-3); }
    .sw { inline-size: 1.125rem; block-size: 1.125rem; font-size: var(--t-xs); }
    .none { display: none; }
    .sites { grid-template-columns: auto auto auto; column-gap: var(--s-2); margin-top: var(--s-1); padding-top: var(--s-1); }
    .foot { margin-top: var(--s-1); padding-top: var(--s-1); }
    button { inline-size: 1.5rem; block-size: 1.5rem; position: relative; }
    button::after { content: ''; position: absolute; inset: -0.625rem; }
  }
</style>
