<script lang="ts">
  import { LEGAL } from '../lib/legal';
  import { t } from '../lib/i18n.svelte';
  import LangToggle from './LangToggle.svelte';
  /** compact: one small row, for the map's controls panel */
  let { compact = false }: { compact?: boolean } = $props();
</script>

<nav class="links" class:compact aria-label={t('nav.label')}>
  <a href="/">{t('nav.story')}</a>
  <a href="/map">{t('nav.map')}</a>
  <a href="/method">{t('nav.method')}</a>
  <a href="/privacy">{t('nav.privacy')}</a>
  <a href="/imprint">{t('nav.imprint')}</a>
  <a href={LEGAL.repo}>{t('nav.source')}</a>
  <LangToggle />
</nav>

<style>
  .links { display: flex; flex-wrap: wrap; gap: var(--s-2) var(--s-4); font-size: var(--t-sm); }
  .compact { gap: 0 var(--s-3); font-size: var(--t-xs); }
  a { color: var(--slate); text-underline-offset: 0.2em; display: inline-flex; align-items: center; min-block-size: 1.5rem; }
  a:focus-visible { outline: 2px solid var(--focus); outline-offset: 2px; }
  @media (max-width: 45rem) { a { min-block-size: 2.75rem; } }
</style>
