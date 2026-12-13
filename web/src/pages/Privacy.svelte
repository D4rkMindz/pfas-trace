<script lang="ts">
  import { LEGAL } from '../lib/legal';
  import { t } from '../lib/i18n.svelte';
  import { reset } from '../lib/consent.svelte';
  import Linked from '../ui/Linked.svelte';
</script>

<h1>{t('privacy.h1')}</h1>
<p class="lede">{t('privacy.lede')}</p>

<h2>{t('privacy.operator')}</h2>
<p>{LEGAL.name}, {LEGAL.address.join(', ')}, <a href="mailto:{LEGAL.email}">{LEGAL.email}</a>.</p>

<h2>{t('privacy.server.h')}</h2>
<p>{t('privacy.server.p', { days: LEGAL.logRetentionDays })}</p>

{#if import.meta.env.VITE_GA_ID}
  <h2>{t('privacy.ga.h')}</h2>
  <p><Linked text={t('privacy.ga.p')} /> <button type="button" onclick={reset}>{t('privacy.ga.reset')}</button></p>
{/if}

<h2>{t('privacy.not.h')}</h2>
<ul>
  <li>{t('privacy.not.1')}</li>
  <li>{t('privacy.not.2')}</li>
  <li>{t('privacy.not.3a')}<code>localStorage</code>{t('privacy.not.3b')}</li>
  <li>{t('privacy.not.4')}</li>
</ul>
<p>{t('privacy.nodata')}</p>

<h2>{t('privacy.rights.h')}</h2>
<p><Linked text={t('privacy.rights.p')} /></p>
