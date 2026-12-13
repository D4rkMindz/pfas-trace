<script lang="ts">
  import { consent, grant, deny } from '../lib/consent.svelte';
  import { t } from '../lib/i18n.svelte';
</script>

{#if consent.state === 'unknown'}
  <aside class="bar" aria-label={t('consent.label')}>
    <p>{t('consent.text')} <a href="/privacy">{t('consent.more')}</a></p>
    <div class="actions">
      <button type="button" onclick={deny}>{t('consent.decline')}</button>
      <button type="button" class="accept" onclick={grant}>{t('consent.accept')}</button>
    </div>
  </aside>
{/if}

<style>
  .bar { position: fixed; inset-inline: var(--s-4); inset-block-end: var(--s-4); z-index: 1000; max-inline-size: 26rem; margin-inline-start: auto; background: var(--on-slate); color: var(--ink); box-shadow: var(--shadow-pop); border-radius: var(--radius); font-family: var(--font-ui); font-size: var(--t-sm); }
  p { margin: 0; padding: var(--s-4); line-height: 1.45; }
  a { color: var(--slate); text-underline-offset: 0.2em; }
  .actions { display: grid; grid-template-columns: 1fr 1fr; border-block-start: 1px solid var(--sea); }
  button { min-block-size: 2.75rem; border: 0; background: none; color: var(--ink); font: inherit; font-weight: 600; cursor: pointer; }
  .accept { background: var(--slate); color: var(--on-slate); }
  button:focus-visible, a:focus-visible { outline: 2px solid var(--focus); outline-offset: 2px; }
</style>
