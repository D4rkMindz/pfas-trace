import AxeBuilder from '@axe-core/playwright';
import { expect, test, type Page } from '@playwright/test';

const TAGS = ['wcag2a', 'wcag2aa', 'wcag21aa', 'wcag22aa'];
const measures = (page: Page, name: string) =>
  page.evaluate((n) => performance.getEntriesByName(n).map((e) => e.duration), name);
const free = async (page: Page) => {
  await page.goto('/map');
  await page.waitForFunction(() => performance.getEntriesByName('map-interactive').length > 0);
};
// Dots sit about every 14 px, so a coarse grid of clicks finds one; a miss opens the what-if card, which the next click replaces.
async function openInspector(page: Page) {
  for (let y = 200; y < 650; y += 30)
    for (let x = 300; x < 1000; x += 30) {
      await page.mouse.click(x, y);
      if (await page.getByRole('complementary', { name: 'Place inspector' }).isVisible()) return;
      await page.waitForTimeout(40);
    }
  throw new Error('no dot found');
}
// A click that misses every dot is a what-if point; scan until the model answers.
async function openWhatIf(page: Page) {
  for (let x = 330; x < 1000; x += 37)
    for (let y = 120; y < 700; y += 41) {
      await page.mouse.click(x, y);
      if (await page.getByRole('complementary', { name: 'What-if prediction' }).isVisible()) {
        try { await page.getByText('80% interval').waitFor({ timeout: 1500 }); return; } catch { /* outside France or a dot */ }
      }
    }
  throw new Error('no prediction');
}
const report = (name: string, v: number | string) => console.log(`BUDGET ${name}: ${v}`);

test('cold load to interactive map < 1.5 s at 50 Mbit/s, 20 ms', async ({ page }) => {
  const cdp = await page.context().newCDPSession(page);
  await cdp.send('Network.enable');
  await cdp.send('Network.emulateNetworkConditions', { offline: false, latency: 20, downloadThroughput: 50e6 / 8, uploadThroughput: 50e6 / 8 });
  await cdp.send('Network.setCacheDisabled', { cacheDisabled: true });
  await page.goto('/map');
  await page.waitForFunction(() => performance.getEntriesByName('map-interactive').length > 0);
  const t = await page.evaluate(() => performance.getEntriesByName('map-interactive')[0]!.startTime);
  report('cold load ms', t.toFixed(0));
  expect(t).toBeLessThan(1500);
});

test('filter change repaints < 50 ms (worker path)', async ({ page }) => {
  await free(page);
  const before = (await measures(page, 'filter')).length;
  await page.getByRole('checkbox', { name: 'Groundwater' }).uncheck();
  await page.waitForFunction((n) => performance.getEntriesByName('filter').length > n, before);
  const d = await measures(page, 'filter');
  const last = d.at(-1)!;
  report('filter change ms', last.toFixed(1));
  expect(last).toBeLessThan(50);
});

test('pan keeps >= 55 fps median over 3 s', async ({ page }) => {
  await free(page);
  await page.evaluate(() => {
    const w = window as unknown as { dt: number[] };
    w.dt = [];
    let last = performance.now();
    const tick = (t: number) => { w.dt.push(t - last); last = t; requestAnimationFrame(tick); };
    requestAnimationFrame(tick);
  });
  await page.mouse.move(640, 400);
  await page.mouse.down();
  const start = Date.now();
  for (let i = 0; Date.now() - start < 3000; i++) {
    await page.mouse.move(640 + 120 * Math.sin(i / 8), 400 + 80 * Math.cos(i / 8));
    await page.waitForTimeout(8);
  }
  await page.mouse.up();
  const dt = (await page.evaluate(() => (window as unknown as { dt: number[] }).dt)).slice(1).sort((a, b) => a - b);
  const fps = 1000 / dt[Math.floor(dt.length / 2)]!;
  report('pan fps median', fps.toFixed(1));
  expect(fps).toBeGreaterThanOrEqual(55);
});

test('inspector opens < 100 ms after the click', async ({ page }) => {
  await free(page);
  await openInspector(page);
  await page.waitForFunction(() => performance.getEntriesByName('inspector-open').length > 0);
  const d = (await measures(page, 'inspector-open')).at(-1)!;
  report('inspector open ms', d.toFixed(1));
  expect(d).toBeLessThan(100);
});

test.describe('axe (WCAG 2.2 AA)', () => {
  const clean = async (page: Page) => {
    const { violations } = await new AxeBuilder({ page }).withTags(TAGS).analyze();
    expect(violations.map((v) => `${v.id}: ${v.nodes.map((n) => n.target.join(' ')).join(', ')}`)).toEqual([]);
  };
  test('story', async ({ page }) => {
    await page.goto('/');
    await page.waitForSelector('#c1 img');
    await clean(page);
  });
  test('free map', async ({ page }) => { await free(page); await clean(page); });
  test('inspector', async ({ page }) => {
    await free(page);
    await openInspector(page);
    await page.getByRole('heading', { level: 2 }).first().waitFor();
    await page.waitForTimeout(400); // the card unfolds
    await clean(page);
  });
  test('what-if', async ({ page }) => {
    await free(page);
    await openWhatIf(page);
    await page.waitForTimeout(600); // the number counts up
    await clean(page);
  });
});

test('story: every figure loads and the button opens the map', async ({ page }) => {
  await page.goto('/');
  await page.waitForSelector('#c9');
  const imgs = page.locator('article img');
  const n = await imgs.count();
  expect(n).toBeGreaterThanOrEqual(7);
  for (let i = 0; i < n; i++) {
    await imgs.nth(i).scrollIntoViewIfNeeded();
    await expect.poll(() => imgs.nth(i).evaluate((e: HTMLImageElement) => e.complete && e.naturalWidth > 0)).toBe(true);
  }
  await page.getByRole('link', { name: 'Explore the map' }).click();
  await expect(page).toHaveURL(/\/map$/);
  await page.waitForFunction(() => performance.getEntriesByName('map-interactive').length > 0);
  await openWhatIf(page);
});

test('keyboard: skip link to a prediction', async ({ page }) => {
  await page.goto('/');
  await page.waitForSelector('#c1');
  await page.keyboard.press('Tab');
  await expect(page.getByRole('link', { name: 'Skip to the map' })).toBeFocused();
  await page.keyboard.press('Enter');
  await expect(page).toHaveURL(/\/map$/);
  await page.waitForFunction(() => performance.getEntriesByName('map-interactive').length > 0);
  const canvas = page.locator('.maplibregl-canvas');
  for (let i = 0; i < 5 && !(await canvas.evaluate((e) => e === document.activeElement)); i++) await page.keyboard.press('Tab');
  await expect(canvas).toBeFocused();
  for (let i = 0; i < 4; i++) await page.keyboard.press('='); // zoomed in, the crosshair rarely sits on a dot
  await page.waitForTimeout(1500);
  const what = page.getByText('80% interval');
  for (let i = 0; i < 6 && !(await what.isVisible()); i++) {
    await page.keyboard.press('Enter');
    await page.waitForTimeout(500);
    if (await what.isVisible()) break;
    await page.keyboard.press('Escape'); // a dot was hit: close the inspector and nudge the map
    await page.waitForTimeout(400);
    await page.locator('.maplibregl-canvas').focus();
    await page.keyboard.press('ArrowRight');
    await page.waitForTimeout(600);
  }
  await expect(what).toBeVisible();
});
