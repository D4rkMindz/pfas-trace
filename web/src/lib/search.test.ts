import { describe, expect, it } from 'vitest';
import { fold, searchCommunes, type Commune } from './search';

const L: Commune[] = [['Saint-Étienne', 4.39, 45.43, '42'], ['Saint-Denis', 2.36, 48.93, '93'], ['Stains', 2.38, 48.95, '93'], ['Évry', 2.43, 48.63, '91'], ["L'Abergement", 4.9, 46.1, '01'], ['Saint-Denis', 1, 2, '10']];

describe('search', () => {
  it('folds accents, case and punctuation', () => {
    expect(fold('Saint-Étienne')).toBe('saint etienne');
    expect(searchCommunes(L, 'EVRY').map((c) => c[0])).toEqual(['Évry']);
    expect(searchCommunes(L, "l abe")).toHaveLength(1);
  });
  it('matches prefixes only, alphabetical with département tie-break', () => {
    expect(searchCommunes(L, 'saint').map((c) => c[0] + c[3])).toEqual(['Saint-Denis10', 'Saint-Denis93', 'Saint-Étienne42']);
    expect(searchCommunes(L, 'tien')).toEqual([]);
    expect(searchCommunes(L, '  ')).toEqual([]);
  });
  it('caps results', () => {
    expect(searchCommunes(L, 's', 2)).toHaveLength(2);
  });
});
