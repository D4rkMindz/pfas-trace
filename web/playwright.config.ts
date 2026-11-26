import { defineConfig, devices } from '@playwright/test';

// Needs `pnpm build` first (make ui-check does it). The API is the real one on a synthetic snapshot.
export default defineConfig({
  testDir: './tests/e2e',
  workers: 1,
  timeout: 60_000,
  reporter: 'list',
  use: { baseURL: 'http://127.0.0.1:4173', viewport: { width: 1280, height: 800 } },
  // The fps budget needs a real GPU: headless Chromium falls back to SwiftShader (about 5 fps), so ask for Metal on macOS.
  projects: [{ name: 'chromium', use: { ...devices['Desktop Chrome'], viewport: { width: 1280, height: 800 },
    launchOptions: { args: process.platform === 'darwin' ? ['--use-angle=metal', '--ignore-gpu-blocklist', '--enable-gpu'] : ['--ignore-gpu-blocklist', '--enable-gpu'] } } }],
  webServer: [
    { command: 'uv run python tests/fixtures/serve_fixture.py', cwd: '..', url: 'http://127.0.0.1:8765/api/meta', timeout: 300_000, reuseExistingServer: false },
    { command: 'pnpm exec vite preview --config tests/e2e/vite.e2e.config.ts --host 127.0.0.1 --port 4173 --strictPort', url: 'http://127.0.0.1:4173', reuseExistingServer: false },
  ],
});
