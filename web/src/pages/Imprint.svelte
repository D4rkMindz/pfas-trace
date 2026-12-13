<script lang="ts">
  import { LEGAL } from '../lib/legal';
  import { t } from '../lib/i18n.svelte';
  import Linked from '../ui/Linked.svelte';
</script>

<h1>{t('imprint.h1')}</h1>
<p class="lede">{t('imprint.lede')}</p>

<h2>{t('imprint.operator')}</h2>
<p>
  {LEGAL.name}<br />
  {#each LEGAL.address as line (line)}{line}<br />{/each}
  <a href="mailto:{LEGAL.email}">{LEGAL.email}</a>
</p>
<p><Linked text={t('imprint.project')} /></p>

<h2>{t('imprint.health.h')}</h2>
<p>{t('imprint.health.p')}</p>

<h2>{t('imprint.links.h')}</h2>
<p>{t('imprint.links.p')}</p>

<h2>{t('imprint.credits.h')}</h2>
<ul>
  <li><Linked text={t('imprint.credit.1')} /></li>
  <li><Linked text={t('imprint.credit.2')} /></li>
</ul>
