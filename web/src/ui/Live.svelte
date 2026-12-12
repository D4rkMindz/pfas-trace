<script lang="ts">
  /** A number or name computed from the current data (/api/story); the page states once what the underline means. */
  let { value }: { value: string } = $props();
</script>

<span class="live" title="Live: computed from the current data and model">{value}</span>

<style>
  .live { text-decoration: underline dotted; text-decoration-thickness: 1px; text-underline-offset: 0.2em; text-decoration-color: color-mix(in srgb, currentColor 55%, transparent); cursor: help; }
</style>
