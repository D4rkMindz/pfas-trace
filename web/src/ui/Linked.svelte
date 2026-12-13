<script lang="ts">
  import { linkify } from '../lib/links';
  import { i18n } from '../lib/i18n.svelte';
  /** translated text; known source and institution names in it become links */
  let { text }: { text: string } = $props();
</script>

{#each linkify(text, i18n.lang) as p, i (i)}{#if p.href}<a href={p.href}>{p.text}</a>{:else}{p.text}{/if}{/each}
