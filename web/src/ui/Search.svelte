<script lang="ts">
  import { t } from '../lib/i18n.svelte';
  import { searchCommunes, type Commune } from '../lib/search';

  let { onpick }: { onpick: (c: Commune) => void } = $props();
  let list: Commune[] = $state([]);
  let loading: Promise<void> | undefined;
  let failed = $state(false);
  let q = $state('');
  let at = $state(0);
  let open = $state(false);
  const hits = $derived(searchCommunes(list, q));

  // Lazy: the 36k-row file is fetched on first focus only.
  function load() {
    loading ??= fetch('/geo/communes.json').then((r) => r.json()).then((x) => { list = x; failed = false; }, () => { failed = true; loading = undefined; });
  }
  function pick(c: Commune) { q = c[0]; open = false; onpick(c); }
  function key(e: KeyboardEvent) {
    if (e.key === 'ArrowDown') { e.preventDefault(); open = true; at = (at + 1) % Math.max(hits.length, 1); }
    else if (e.key === 'ArrowUp') { e.preventDefault(); at = (at - 1 + hits.length) % Math.max(hits.length, 1); }
    else if (e.key === 'Enter' && open && hits[at]) { e.preventDefault(); pick(hits[at]!); }
    else if (e.key === 'Escape') open = false;
  }
</script>

<div class="search">
  <label for="commune">{t('search.label')}</label>
  <input id="commune" type="search" role="combobox" autocomplete="off" aria-expanded={open && hits.length > 0} aria-controls="commune-list" aria-activedescendant={open && hits[at] ? `c-${at}` : undefined}
    bind:value={q} onfocus={load} oninput={() => { open = true; at = 0; }} onkeydown={key} onblur={() => (open = false)} placeholder="Saint-Étienne" />
  {#if failed}<p class="msg">{t('search.failed')}</p>{/if}
  {#if open && q && !failed && list.length > 0 && hits.length === 0}<p class="msg">{t('search.none', { q })}</p>{/if}
  {#if open && hits.length > 0}
    <ul id="commune-list" role="listbox">
      {#each hits as c, i (c[0] + c[3])}
        <li id="c-{i}" role="option" aria-selected={i === at} onmousedown={(e) => { e.preventDefault(); pick(c); }}>{c[0]} <span class="num">{c[3]}</span></li>
      {/each}
    </ul>
  {/if}
</div>

<style>
  .search { position: relative; display: grid; gap: var(--s-1); }
  label { font: 600 var(--t-xs)/1.2 var(--font-ui); color: var(--ink-dim); }
  input { font: var(--t-sm)/1.2 var(--font-ui); padding: var(--s-2); border: 1px solid var(--ink-dim); border-radius: var(--radius); background: #fff; color: var(--ink); min-block-size: 2.25rem; }
  input::placeholder { color: var(--ink-dim); }
  ul { position: absolute; top: 100%; left: 0; right: 0; z-index: 2; margin: 2px 0 0; padding: 0; list-style: none; background: #fff; box-shadow: var(--shadow-pop); border-radius: var(--radius); }
  li { display: flex; justify-content: space-between; padding: var(--s-2); font-size: var(--t-sm); cursor: pointer; }
  li span { color: var(--ink-dim); }
  li[aria-selected='true'], li:hover { background: var(--slate); color: var(--on-slate); }
  li[aria-selected='true'] span, li:hover span { color: var(--on-slate-dim); }
  .msg { margin: 0; font-size: var(--t-xs); color: var(--ink-dim); }
</style>
