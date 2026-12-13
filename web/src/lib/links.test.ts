import { describe, expect, it } from 'vitest';
import { linkify } from './links';
import { en } from './i18n/en';
import { de } from './i18n/de';

describe('linkify', () => {
  it('links names inside text and keeps the rest', () => {
    expect(linkify('Data: the CNRS PFAS Data Hub and the Forever Pollution Project.', 'en')).toEqual([
      { text: 'Data: the CNRS ' },
      { text: 'PFAS Data Hub', href: 'https://pdh.cnrs.fr' },
      { text: ' and the ' },
      { text: 'Forever Pollution Project', href: 'https://foreverpollution.eu' },
      { text: '.' },
    ]);
  });

  it('picks the link for the current language', () => {
    expect(linkify('Google Ireland Ltd', 'de')[0]?.href).toBe('https://policies.google.com/privacy?hl=de');
  });

  // Guards the copy: renaming a source in a dictionary would silently drop its link.
  it.each([['en', en], ['de', de]] as const)('%s text links both data sources and HSLU', (lang, dict) => {
    const hrefs = Object.values(dict).flatMap((s) => linkify(s, lang).map((p) => p.href)).filter(Boolean);
    expect(hrefs).toEqual(expect.arrayContaining(['https://pdh.cnrs.fr', 'https://foreverpollution.eu', expect.stringContaining('hslu.ch')]));
  });
});
