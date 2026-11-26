<script lang="ts">
  import { LEVEL_LABELS, type Level, type UnitGroup } from '../lib/levels';

  let { cutoffs, unit = 'ng/l', group = 'water' }: { cutoffs: [number, number]; unit?: string; group?: UnitGroup } = $props();
  let open = $state(false);
  const [a, b] = $derived(cutoffs);
  const ranges: Record<Level, string> = $derived({ 1: '0', 2: `< ${a}`, 3: `${a} to ${b}`, 4: `> ${b}` });
  const levels: Level[] = [1, 2, 3, 4];
</script>

<aside class="legend" aria-label="Legend">
  <ol>
    {#each levels as l (l)}
      <li style="--c: var(--lvl-{l})">
        <span class="sw num" aria-hidden="true">{l}</span>
        <span class="txt"><b>{LEVEL_LABELS[l]}</b><span class="num">{ranges[l]}</span></span>
      </li>
    {/each}
    <li class="none">
      <span class="sw" aria-hidden="true"></span>
      <span class="txt"><b>No data</b></span>
    </li>
  </ol>
  <div class="foot">
    <span>{unit}{group === 'solid' ? ', quartiles of detected values' : ''}</span>
    <button type="button" aria-expanded={open} aria-controls="legend-note" aria-label="About these levels" onclick={() => (open = !open)}>i</button>
  </div>
  {#if open}
    <p id="legend-note" class="note">
      Levels 3 and 4 start at the EU drinking-water limits: 100 ng/l for the sum of 20 PFAS and 500 ng/l for total PFAS
      (Directive (EU) 2020/2184, in force from 12 January 2026). A lab's PFAS sum can include other compounds. This map
      gives no official health advice. Sources: Forever Pollution Project, CNRS PFAS Data Hub.
    </p>
  {/if}
</aside>

<style>
  .legend { position: fixed; top: var(--s-4); right: var(--s-4); z-index: 5; width: 12.5rem; background: var(--land); box-shadow: var(--shadow-pop); border-radius: var(--radius); padding: var(--s-3); font-size: var(--t-xs); }
  ol { list-style: none; margin: 0; padding: 0; display: grid; gap: var(--s-1); }
  li { display: flex; align-items: center; gap: var(--s-2); }
  .sw { display: grid; place-items: center; inline-size: 1.5rem; block-size: 1.5rem; flex: none; background: var(--c); color: #fff; font: 600 var(--t-sm)/1 var(--font-caption); border-radius: 1px; }
  .none .sw { background: rgb(200 206 212); }
  .txt { display: flex; justify-content: space-between; flex: 1; gap: var(--s-2); }
  .txt b { font-weight: 600; }
  .txt span { color: var(--ink-dim); }
  .foot { display: flex; justify-content: space-between; align-items: center; margin-top: var(--s-2); padding-top: var(--s-2); border-top: 1px solid var(--sea); color: var(--ink-dim); }
  button { inline-size: 1.5rem; block-size: 1.5rem; touch-action: manipulation; border: 1px solid var(--ink-dim); background: transparent; border-radius: 50%; font: italic 600 var(--t-sm)/1 var(--font-ui); cursor: pointer; transition: background var(--dur) var(--ease-out), color var(--dur) var(--ease-out); }
  button:hover, button[aria-expanded='true'] { background: var(--slate); color: var(--on-slate); }
  .note { margin: var(--s-2) 0 0; line-height: 1.5; color: var(--ink); max-inline-size: 36ch; }
  @media (max-width: 45rem) { button { inline-size: 2.75rem; block-size: 2.75rem; } }
  @media (max-width: 40rem) { .legend { inline-size: 9.5rem; top: var(--s-2); right: var(--s-2); } .txt span { display: none; } }
</style>
