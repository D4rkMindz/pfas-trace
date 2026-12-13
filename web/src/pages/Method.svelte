<script lang="ts">
  import { fetchMeta, fetchStory, type Meta } from '../lib/api';
  import { count, percent as pct } from '../lib/format';
  import { i18n, t } from '../lib/i18n.svelte';
  import type { Story } from '../lib/story';
  import { LEGAL } from '../lib/legal';

  let champion = $state<Meta['champion']>();
  let model = $state<Story['model']>();
  $effect(() => {
    const ctl = new AbortController();
    // A failed request leaves the neutral fallback text below.
    fetchMeta(ctl.signal).then((m) => (champion = m.champion), () => {});
    fetchStory(ctl.signal).then((s) => (model = s.model), () => {});
    return () => ctl.abort();
  });
  const percent = (v: number) => pct(v, i18n.lang);
  const fx = (v: number) => `${(i18n.lang === 'de' ? v.toFixed(1).replace('.', ',') : v.toFixed(1))}×`;
  import Linked from '../ui/Linked.svelte';
</script>

<h1>{t('method.h1')}</h1>
<p class="lede">{t('method.lede')}</p>

<h2>{t('method.predicts.h')}</h2>
<p>{t('method.predicts.p')}</p>

<h2>{t('method.valid.h')}</h2>
<p>{t('method.valid.p')}</p>
{#if champion}
  <table>
    <tbody>
      <tr><th scope="row">{t('method.served')}</th><td>{t('method.servedValue', { run: champion.run_name, family: champion.family, version: champion.version })}</td></tr>
      <tr><th scope="row">{t('method.rmse')}</th><td>{champion.test_rmse.toFixed(2)}</td></tr>
      <tr><th scope="row">{t('method.r2')}</th><td>{champion.test_r2.toFixed(2)}</td></tr>
      {#if model}<tr><th scope="row">{t('method.typical')}</th><td>{t('method.factor', { f: fx(model.typical_factor) })}</td></tr>{/if}
      {#if model?.green_ok != null && model.pfas_ok != null}
        <tr><th scope="row">{t('method.green')}</th><td>{t('method.greenValue', { ok: percent(model.green_ok), pfas: percent(model.pfas_ok) })}</td></tr>
        <tr><th scope="row">{t('method.chemicals')}</th><td>{model.chemicals == null ? '' : count(model.chemicals)}</td></tr>
      {/if}
    </tbody>
  </table>
  <p>{t('method.live')}</p>
{:else}
  <p>{t('method.noLive')}</p>
{/if}

<h2>{t('method.fails.h')}</h2>
<ul>
  <li><strong>{t('method.f1.b')}</strong> {t('method.f1')}</li>
  <li><strong>{t('method.f2.b')}</strong> {t('method.f2')}</li>
  <li><strong>{t('method.f3.b')}</strong> {t('method.f3')}</li>
  <li><strong>{t('method.f4.b')}</strong> {t('method.f4')}</li>
  <li><strong>{t('method.f5.b')}</strong> {t('method.f5')}</li>
  <li><strong>{t('method.f6.b')}</strong> {t('method.f6')}</li>
</ul>

<h2>{t('method.ai.h')}</h2>
<p>{t('method.ai.p')}</p>

<h2>{t('method.human.h')}</h2>
<ul>
  <li>{t('method.h1.li')}</li>
  <li>{t('method.h2.li')}</li>
  <li>{t('method.h3.li')}</li>
</ul>

<h2>{t('method.repro.h')}</h2>
<ul>
  <li><a href={LEGAL.repo}>{t('method.repro.code')}</a>{t('method.repro.codeAfter')}</li>
  <li><a href={LEGAL.mlflow}>{t('method.repro.mlflow')}</a>{t('method.repro.mlflowAfter')}</li>
  <li><Linked text={t('method.repro.data')} /></li>
</ul>
