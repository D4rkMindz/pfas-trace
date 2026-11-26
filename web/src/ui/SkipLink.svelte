<script lang="ts">
  let { onskip }: { onskip: () => void } = $props();
</script>

<a class="skip" href="#map" onclick={onskip}>Skip to the map</a>

<style>
  .skip { position: fixed; top: var(--s-4); left: var(--s-4); z-index: 6; padding: var(--s-2) var(--s-3); background: var(--slate); color: var(--on-slate); font-size: var(--t-sm); border-radius: var(--radius); }
  .skip:focus-visible { outline: 2px solid var(--focus); outline-offset: 2px; }
</style>
