<script lang="ts">
  import { messages, nextMessage } from '../lib/spinner';
  import { t } from '../lib/i18n.svelte';

  let { label }: { label?: string } = $props();
  let msg = $state(nextMessage('', messages()));

  // Each message stays 1.6 to 2.4 s; the visible line is aria-hidden so screen readers hear `label` once.
  $effect(() => {
    let t: ReturnType<typeof setTimeout>;
    const tick = () => { msg = nextMessage(msg, messages()); t = setTimeout(tick, 1600 + Math.random() * 800); };
    t = setTimeout(tick, 1600 + Math.random() * 800);
    return () => clearTimeout(t);
  });
</script>

<div class="spin">
  <span class="sr" role="status">{label ?? t('spin.loading')}</span>
  <i class="ring" aria-hidden="true"></i>
  <p aria-hidden="true">{msg}</p>
</div>

<style>
  .spin { display: grid; justify-items: center; gap: var(--s-2); padding: var(--s-4) 0; color: var(--ink); }
  .ring { inline-size: 2rem; block-size: 2rem; border: 3px solid var(--sea); border-top-color: var(--slate); border-radius: 50%; animation: spin 0.9s linear infinite; }
  p { margin: 0; min-block-size: 2.5em; max-inline-size: 16rem; text-align: center; font-size: var(--t-sm); color: var(--ink-dim); }
  .sr { position: absolute; inline-size: 1px; block-size: 1px; overflow: hidden; clip-path: inset(50%); }
  @keyframes spin { to { transform: rotate(360deg); } }
  @keyframes pulse { 50% { opacity: 0.35; } }
  @media (prefers-reduced-motion: reduce) { .ring { animation: pulse 1.6s ease-in-out infinite; } }
</style>
