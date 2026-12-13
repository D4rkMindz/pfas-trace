<script lang="ts">
  import { i18n, setLang, t } from '../lib/i18n.svelte';
  const langs = [['en', 'EN'], ['de', 'DE']] as const;
</script>

<div class="lang" role="group" aria-label={t('lang.label')}>
  {#each langs as [l, label], i (l)}
    {#if i}<span aria-hidden="true">|</span>{/if}
    <button type="button" lang={l} aria-pressed={i18n.lang === l} onclick={() => setLang(l)}>{label}</button>
  {/each}
</div>

<style>
  .lang { display: inline-flex; align-items: center; gap: var(--s-1); font-size: var(--t-sm); color: var(--ink-dim); }
  button { min-block-size: 1.75rem; min-inline-size: 1.75rem; padding: 0 var(--s-1); border: 0; background: none; color: var(--slate); font: inherit; cursor: pointer; text-underline-offset: 0.2em; }
  button[aria-pressed='true'] { font-weight: 700; text-decoration: underline; color: var(--ink); }
  button:focus-visible { outline: 2px solid var(--focus); outline-offset: 2px; }
  @media (max-width: 45rem) { button { min-block-size: 2.75rem; min-inline-size: 2.75rem; } }
</style>
