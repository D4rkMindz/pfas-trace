<script lang="ts">
  import { fetchHealth } from './lib/api';

  let status = $state('checking API...');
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
<p id="status">{status}</p>

<style>
  :global(*, *::before, *::after) { box-sizing: border-box; }
  :global(html, body) { margin: 0; height: 100%; }
  #map { position: fixed; inset: 0; }
  #status { position: fixed; left: 0; bottom: 0; margin: 0; padding: 0.25rem 0.5rem; }
</style>
