import { t, type Key } from './i18n.svelte';

/** The jokes in the current language (keys spin.0 to spin.7). */
export const messages = (): string[] => Array.from({ length: 8 }, (_, i) => t(`spin.${i}` as Key));

/** A random message that differs from `prev` (rnd is injectable for tests). */
export function nextMessage(prev: string, list: string[] = messages(), rnd = Math.random): string {
  const rest = list.filter((m) => m !== prev);
  return rest.length ? rest[Math.floor(rnd() * rest.length)]! : prev;
}
