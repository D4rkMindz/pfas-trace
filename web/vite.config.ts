import { createReadStream, statSync } from 'node:fs';
import { resolve } from 'node:path';
import { svelte } from '@sveltejs/vite-plugin-svelte';
import { defineConfig, type Plugin } from 'vite';

const TILES = resolve(import.meta.dirname, '../appdata/tiles');

// Dev-only static server for PMTiles; Range support is what PMTiles needs.
function tiles(): Plugin {
  return {
    name: 'dev-tiles',
    configureServer(server) {
      server.middlewares.use('/tiles', (req, res, next) => {
        const file = resolve(TILES, '.' + decodeURIComponent((req.url ?? '/').split('?')[0]!));
        let size: number;
        try {
          if (!file.startsWith(TILES)) return next();
          const st = statSync(file);
          if (!st.isFile()) return next();
          size = st.size;
        } catch {
          return next();
        }
        res.setHeader('Accept-Ranges', 'bytes');
        const m = /^bytes=(\d*)-(\d*)$/.exec(req.headers.range ?? '');
        if (!m) {
          res.setHeader('Content-Length', size);
          return createReadStream(file).pipe(res);
        }
        const start = m[1] ? Number(m[1]) : size - Number(m[2]);
        const end = m[1] && m[2] ? Math.min(Number(m[2]), size - 1) : size - 1;
        if (start > end || start >= size) {
          res.statusCode = 416;
          res.setHeader('Content-Range', `bytes */${size}`);
          return res.end();
        }
        res.statusCode = 206;
        res.setHeader('Content-Range', `bytes ${start}-${end}/${size}`);
        res.setHeader('Content-Length', end - start + 1);
        createReadStream(file, { start, end }).pipe(res);
      });
    },
  };
}

export default defineConfig({
  plugins: [svelte(), tiles()],
  server: { proxy: { '/api': 'http://localhost:8000' } },
  build: {
    rollupOptions: {
      output: {
        manualChunks: (id) =>
          /node_modules\/(maplibre-gl|@deck\.gl|@luma\.gl|@math\.gl|@loaders\.gl)\//.test(id) ? 'map' : undefined,
      },
    },
  },
});
