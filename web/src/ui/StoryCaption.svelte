<script lang="ts">
  import { animate } from '../lib/spring';
  import { renderText, type Chapter, type Story } from '../lib/story';
  import LowerThird from './LowerThird.svelte';

  let { chapter, story }: { chapter: Chapter; story: Story } = $props();
  const fig = $derived(chapter.figure?.(story));
  let shown = $state(0);
  const reduce = typeof matchMedia === 'function' && matchMedia('(prefers-reduced-motion: reduce)').matches;

  $effect(() => {
    const to = fig?.value ?? 0;
    if (reduce) { shown = to; return; }
    return animate(shown, to, (v) => (shown = v));
  });
</script>

<LowerThird figure={fig && fig.caption ? fig.fmt(shown) : undefined} caption={fig?.caption}>
  {renderText(chapter, story)}
</LowerThird>
