<script lang="ts">
  import type { Snippet } from 'svelte';

  let { figure, caption, children }: { figure?: string; caption?: string; children: Snippet } = $props();
</script>

<section class="third" aria-live="polite">
  {#if figure}
    <div class="fig num">
      <strong>{figure}</strong>
      {#if caption}<span>{caption}</span>{/if}
    </div>
  {/if}
  <p>{@render children()}</p>
</section>

<style>
  .third { position: fixed; left: var(--s-4); bottom: 4.25rem; z-index: 4; display: flex; align-items: stretch; max-inline-size: min(46rem, calc(100vw - 2 * var(--s-4))); background: var(--slate); color: var(--on-slate); box-shadow: var(--shadow-bar); border-radius: var(--radius); overflow: hidden; }
  .fig { display: flex; flex-direction: column; justify-content: center; padding: var(--s-3) var(--s-4); background: var(--slate-2); font-family: var(--font-caption); text-transform: uppercase; letter-spacing: 0.04em; }
  .fig strong { text-transform: none; white-space: nowrap; font-weight: 600; font-size: var(--t-xl); line-height: 1; letter-spacing: 0; }
  .fig span { font-weight: 500; font-size: var(--t-xs); color: var(--on-slate-dim); margin-top: var(--s-1); }
  p { margin: 0; padding: var(--s-3) var(--s-4); font-size: var(--t-md); line-height: 1.4; max-inline-size: 60ch; text-wrap: pretty; }
  @media (max-width: 40rem) { .third { left: 0; right: 0; max-inline-size: none; border-radius: 0; bottom: 3.75rem; } p { font-size: var(--t-sm); } }
</style>
