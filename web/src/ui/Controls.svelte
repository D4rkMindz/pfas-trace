<script lang="ts">
  import type { Meta } from '../lib/api';
  import { named, t, type Key } from '../lib/i18n.svelte';
  import { DIVERGE, SPLITS } from '../map/layers';
  import type { Commune } from '../lib/search';
  import Search from './Search.svelte';
  import SiteFooter from './SiteFooter.svelte';

  type Mode = 'measured' | 'predicted' | 'error' | 'split';
  let { matrices, codes = $bindable(), mode = $bindable(), facilities = $bindable(), dev = false, splits = $bindable(), splitCounts = [0, 0, 0], onfly }: {
    matrices: Meta['matrices']; codes: number[]; mode: Mode; facilities: [boolean, boolean, boolean]; onfly: (c: Commune) => void;
    /** #dev: offer the training split as a colour mode, with one toggle and location count per split */
    dev?: boolean; splits?: [boolean, boolean, boolean]; splitCounts?: number[];
  } = $props();

  const groups = $derived((['water', 'solid'] as const).map((g) => ({ g, items: matrices.filter((m) => m.unit_group === g) })).filter((x) => x.items.length));
  const groupOf = (code: number) => matrices.find((m) => m.code === code)?.unit_group;
  // Units differ between groups, so a selection never mixes them: picking across groups replaces it.
  function toggle(code: number) {
    const same = codes.filter((c) => groupOf(c) === groupOf(code));
    codes = same.includes(code) ? (same.length > 1 ? same.filter((c) => c !== code) : same) : [...same, code];
  }
  const classes = [0, 1, 2] as const;
  const modes = $derived<Mode[]>(['measured', 'predicted', 'error', ...(dev ? ['split' as const] : [])]);
  let open = $state(false);
  let opener: HTMLButtonElement | undefined = $state();
  const rgb = (c: readonly number[]) => `rgb(${c.join(',')})`;
</script>

<button type="button" class="open" bind:this={opener} aria-expanded={open} aria-controls="controls-sheet" onclick={() => (open = !open)}>{t('controls.open')}</button>
<svelte:window onkeydown={(e) => { if (e.key === 'Escape' && open) { open = false; opener?.focus(); } }} />
<section id="controls-sheet" class="controls" class:shut={!open} aria-label={t('controls.label')}>
  <Search onpick={onfly} />
  {#each groups as { g, items } (g)}
    <fieldset>
      <legend>{g === 'water' ? t('controls.water') : t('controls.solid')}</legend>
      {#each items as m (m.code)}
        <label class="chip"><input type="checkbox" checked={codes.includes(m.code)} onchange={() => toggle(m.code)} /><span>{named(m.name)}</span></label>
      {/each}
    </fieldset>
  {/each}
  <fieldset>
    <legend>{t('controls.facilities')}</legend>
    {#each classes as i (i)}
      <label class="chip"><input type="checkbox" checked={facilities[i]} onchange={() => (facilities = facilities.map((v, j) => (j === i ? !v : v)) as [boolean, boolean, boolean])} /><span>{t(`class.${i}` as Key)}</span></label>
    {/each}
  </fieldset>
  <fieldset>
    <legend>{t('controls.colour')}</legend>
    {#each modes as v (v)}
      <label class="chip"><input type="radio" name="mode" value={v} checked={mode === v} onchange={() => (mode = v)} /><span>{t(`mode.${v}` as Key)}</span></label>
    {/each}
    {#if mode === 'error'}
      <div class="div" style="--neg:{rgb(DIVERGE.neg)};--mid:{rgb(DIVERGE.mid)};--pos:{rgb(DIVERGE.pos)}">
        <i aria-hidden="true"></i>
        <span>{t('controls.below')}</span><span>{t('controls.above')}</span>
      </div>
    {:else if mode === 'split' && splits}
      <div class="splits">
        {#each SPLITS as { label, rgb: c }, i (label)}
          <label class="chip"><input type="checkbox" checked={splits[i]} onchange={() => (splits = splits!.map((v, j) => (j === i ? !v : v)) as [boolean, boolean, boolean])} /><span><i style="background:{rgb(c)}" aria-hidden="true"></i>{label} {splitCounts[i]?.toLocaleString()}</span></label>
        {/each}
      </div>
    {/if}
  </fieldset>
  <SiteFooter compact />
</section>

<style>
  .controls { position: fixed; top: 3.5rem; left: var(--s-4); z-index: 5; inline-size: 16rem; max-block-size: calc(100dvh - 3.25rem - 4.5rem); overflow-y: auto; display: grid; gap: var(--s-3); padding: var(--s-3); background: var(--land); box-shadow: var(--shadow-pop); border-radius: var(--radius); font-size: var(--t-sm); }
  fieldset { margin: 0; padding: 0; border: 0; display: flex; flex-wrap: wrap; gap: var(--s-1); }
  legend { padding: 0; margin-block-end: var(--s-1); font: 600 var(--t-xs)/1.2 var(--font-ui); color: var(--ink-dim); }
  .chip { position: relative; }
  .chip input { position: absolute; opacity: 0; inset: 0; margin: 0; cursor: pointer; }
  .chip span { display: block; padding: var(--s-1) var(--s-2); min-block-size: 1.75rem; line-height: 1.25rem; border: 1px solid var(--ink-dim); border-radius: var(--radius); background: transparent; transition: background var(--dur) var(--ease-out), color var(--dur) var(--ease-out); }
  .chip input:checked + span { background: var(--slate); color: var(--on-slate); border-color: var(--slate); }
  .chip input:focus-visible + span { outline: 2px solid var(--focus); outline-offset: 2px; }
  .chip input:not(:checked):hover + span { background: var(--sea); }
  .div { flex-basis: 100%; display: grid; grid-template-columns: 1fr 1fr; gap: 2px var(--s-2); margin-block-start: var(--s-2); font-size: var(--t-xs); color: var(--ink-dim); }
  .div i { grid-column: 1 / -1; block-size: 0.5rem; background: linear-gradient(90deg, var(--neg), var(--mid), var(--pos)); }
  .div span:last-child { text-align: right; }
  .splits { flex-basis: 100%; display: flex; flex-wrap: wrap; gap: var(--s-1); margin-block-start: var(--s-2); }
  .splits i { display: inline-block; inline-size: 0.625rem; block-size: 0.625rem; margin-inline-end: var(--s-1); border-radius: 50%; box-shadow: 0 0 0 1px #fff; }
  .open { display: none; }
  @media (max-width: 45rem) { .open { display: block; position: fixed; top: 3.5rem; left: var(--s-2); z-index: 5; min-block-size: 2.75rem; padding: 0 var(--s-4); background: var(--slate); color: var(--on-slate); border: 0; border-radius: var(--radius); font: inherit; touch-action: manipulation; } .open:focus-visible { outline: 2px solid var(--focus); outline-offset: 2px; } .controls.shut { display: none; } .controls { inset: auto var(--s-2) 4.25rem var(--s-2); inline-size: auto; max-block-size: 40dvh; } .chip span { min-block-size: 2.75rem; line-height: 2.25rem; } }
</style>
