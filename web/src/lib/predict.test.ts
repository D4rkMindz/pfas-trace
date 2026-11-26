import { expect, test } from 'vitest';
import { ApiError, predictFailure, predictView, type Prediction } from './api';

const fac = (id: number) => ({ facility_id: id, name: `F${id}`, city: 'X', category: 'c', type: 't', source_group: 'g', distance_km: id });
const base: Prediction = { level: 2, value: 12, low: 3, high: 40, unit: 'ng/l', p_nonzero: 0.6, nearest: [1, 2, 3, 4, 5, 6].map(fac), attention: null, model_version: 'v1' };

test('view keeps 5 nearest, names attention by facility and sorts by share', () => {
  const v = predictView({ ...base, attention: [{ facility_id: 2, share: 0.1 }, { facility_id: 9, share: 0.7 }] });
  expect(v.nearest).toHaveLength(5);
  expect(v.attention).toEqual([{ name: 'Facility 9', share: 0.7 }, { name: 'F2', share: 0.1 }]);
});

test('missing attention and detection probability map to empty / null', () => {
  const v = predictView({ ...base, p_nonzero: null });
  expect(v.attention).toEqual([]);
  expect(v.detection).toBeNull();
});

test('outside, matrix and year 422s, and other failures', () => {
  expect(predictFailure(new ApiError('/p', 422, 'outside')).message).toBe('Pick a point inside mainland France.');
  expect(predictFailure(new ApiError('/p', 422, 'year')).kind).toBe('bad');
  expect(predictFailure(new ApiError('/p', 500)).message).toContain('HTTP 500');
  expect(predictFailure(new TypeError('Failed to fetch')).kind).toBe('failed');
});
