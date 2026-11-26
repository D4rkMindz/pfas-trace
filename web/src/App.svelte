<script lang="ts">
  import { fetchHealth } from './lib/api';
  import Legend from './ui/Legend.svelte';
  import LowerThird from './ui/LowerThird.svelte';
  import YearRuler from './ui/YearRuler.svelte';

  let status = $state('checking API...');
  let from = $state(2010);
  let to = $state(2026);
  $effect(() => {
    const ctl = new AbortController();
    fetchHealth(ctl.signal).then(
      (h) => (status = `API ${h.status}`),
      (e) => !ctl.signal.aborted && (status = `API unreachable: ${e instanceof Error ? e.message : e}`),
    );
    return () => ctl.abort();
  });
</script>

<div id="map"></div>
<a class="skip" href="#map">Skip to the map</a>
<Legend cutoffs={[100, 500]} />
<LowerThird figure="39 000" caption="places tested">
  Between 2010 and 2026, labs tested places in mainland France for PFAS. {status}.
</LowerThird>
<YearRuler first={2010} last={2026} bind:from bind:to />

<style>
  :global(*, *::before, *::after) { box-sizing: border-box; }
  :global(html, body) { margin: 0; height: 100%; }
  #map { position: fixed; inset: 0; background: var(--sea); }
  .skip { position: fixed; top: var(--s-4); left: var(--s-4); z-index: 6; padding: var(--s-2) var(--s-3); background: var(--slate); color: var(--on-slate); font-size: var(--t-sm); border-radius: var(--radius); }
</style>
