import { expect, test } from 'vitest';
import { de } from './i18n/de';
import { en } from './i18n/en';
import { pickLang } from './i18n.svelte';

test('picks the language: URL, then storage, then browser', () => {
  expect(pickLang('?lang=de', 'en', ['en-US'])).toBe('de');
  expect(pickLang('', 'de', ['en-US'])).toBe('de');
  expect(pickLang('?lang=xx', null, ['de-CH', 'en'])).toBe('de');
  expect(pickLang('', null, ['fr-FR'])).toBe('en');
});

test('German never uses ß and keeps the placeholders', () => {
  for (const k of Object.keys(en) as (keyof typeof en)[]) {
    expect(de[k], k).not.toContain('ß');
    expect(de[k].match(/\{\w+\}/g)?.sort(), k).toEqual(en[k].match(/\{\w+\}/g)?.sort());
  }
});
