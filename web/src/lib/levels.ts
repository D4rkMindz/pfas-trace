export type Level = 1 | 2 | 3 | 4;
export type UnitGroup = 'water' | 'solid';
/** [start of level 3, end of level 3]: value < a is level 2, value <= b is level 3, above is level 4. */
export type Thresholds = Record<UnitGroup, [number, number]>;

export const LEVEL_LABELS: Record<Level, string> = { 1: 'Below detection', 2: 'Detected', 3: 'Elevated', 4: 'High' };
export const LEVEL_COLORS: Record<Level, string> = { 1: '#2b8748', 2: '#836400', 3: '#993e00', 4: '#901e1c' };

export function levelOf(value: number, unitGroup: UnitGroup, thresholds: Thresholds): Level {
  const [a, b] = thresholds[unitGroup];
  if (!(value > 0)) return 1;
  if (value < a) return 2;
  return value <= b ? 3 : 4;
}
