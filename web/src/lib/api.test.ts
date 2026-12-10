import { afterEach, expect, test, vi } from 'vitest';
import { tableFromArrays, tableToIPC } from 'apache-arrow';
import { fetchLocations, fetchMeta, fetchPredict, fetchStory } from './api';

afterEach(() => { vi.unstubAllGlobals(); vi.useRealTimers(); });

const ipc = () =>
  tableToIPC(
    tableFromArrays({
      lon: new Float32Array([2.5, 3.5]),
      day: new Int32Array([10, 20]),
      name: ['Lyon', 'Brest'],
    }),
    'stream',
  );

test('arrow decode returns typed arrays, ETag revalidation keeps previous on 304', async () => {
  const bytes = ipc();
  const fetchMock = vi
    .fn()
    .mockResolvedValueOnce(new Response(bytes as BodyInit, { headers: { ETag: '"a"' } }))
    .mockResolvedValueOnce(new Response(null, { status: 304 }));
  vi.stubGlobal('fetch', fetchMock);

  const first = await fetchLocations();
  expect(first.lon).toBeInstanceOf(Float32Array);
  expect(first.day).toBeInstanceOf(Int32Array);
  expect(Array.from(first.lon!)).toEqual([2.5, 3.5]);
  expect(first.name).toEqual(['Lyon', 'Brest']);

  const second = await fetchLocations();
  expect(second).toBe(first);
  expect(fetchMock.mock.calls[1]![1].headers).toEqual({ 'If-None-Match': '"a"' });
});

test('json fetchers pass the abort signal, build the query and throw on errors', async () => {
  const fetchMock = vi
    .fn()
    .mockResolvedValueOnce(new Response('{"level":2}'))
    .mockResolvedValueOnce(new Response('x', { status: 503 }));
  vi.stubGlobal('fetch', fetchMock);
  const ctl = new AbortController();
  await fetchPredict({ lat: 45, lon: 4, matrix: 'eau', year: 2024 }, ctl.signal);
  expect(fetchMock.mock.calls[0]![0]).toBe('/api/predict?lat=45&lon=4&matrix=eau&year=2024');
  expect(fetchMock.mock.calls[0]![1].signal).toBe(ctl.signal);
  await expect(fetchMeta()).rejects.toThrow('503');
});

test('a 503 "starting" is retried until the API has its snapshot', async () => {
  vi.useFakeTimers();
  const fetchMock = vi
    .fn()
    .mockResolvedValueOnce(new Response('{"status":"starting"}', { status: 503 }))
    .mockResolvedValueOnce(new Response('{"chapters":[]}'));
  vi.stubGlobal('fetch', fetchMock);
  const story = fetchStory();
  await vi.advanceTimersByTimeAsync(2000);
  await expect(story).resolves.toEqual({ chapters: [] });
  expect(fetchMock).toHaveBeenCalledTimes(2);
});
