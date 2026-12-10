// Fails when the gzip size of all built JS except the map chunk and MapLibre's worker (maplibre, deck.gl) exceeds 150 kB.
import { readdirSync, readFileSync } from 'node:fs';
import { gzipSync } from 'node:zlib';

const LIMIT = 150 * 1000;
const dir = new URL('../dist/assets/', import.meta.url);
const files = readdirSync(dir).filter((f) => f.endsWith('.js') && !/^(map|maplibre-gl-worker)-/.test(f));
const total = files.reduce((n, f) => n + gzipSync(readFileSync(new URL(f, dir))).length, 0);
console.log(`app JS without the map chunk: ${(total / 1000).toFixed(1)} kB gzip (${files.join(', ')}), limit 150 kB`);
if (total > LIMIT) process.exit(1);
