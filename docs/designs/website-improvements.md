# Website improvements (pfas.darker.dev)

Plan of 2026-12-13. Scope: legal pages, a method page that covers the DSPRO2 requirements, German next to
English, a loading spinner, motion, performance, a copy pass with stop-slop, and the design guide (DESIGN.md).
Nothing here changes the model or the predictions.

## Requirements this plan answers

DSPRO2 course information (learning goals and GitHub deliverable):

| Requirement | Where the site answers it |
|---|---|
| Honest model validation, fit-for-purpose metrics | Method page: station hold-out split, test metrics of the served champion (live from `/api/meta`, `/api/story`), the 80/80 rule of the green label |
| Human-in-the-loop oversight: people review edge cases and override automated decisions | Measured values always win: the map colours by measurement by default, the inspector shows the lab samples next to the prediction, and every what-if card links to "Report a wrong prediction" (a prefilled GitHub issue) |
| Ethical AI risk (EU AI Act), bias and privacy | Method page: risk class and why, the sampling and lab biases, no personal data; privacy policy |
| Technical results communication, checkable by domain experts | Method page links the source code and the public MLflow (mlflow.darker.dev) |
| Data sheet and AI canvas as markdown in the repo | `docs/datasheet.md`, `docs/ai-canvas.md` (converted from the LaTeX sources, no new content) |
| Reproducible environment with one command | `requirements.txt` exported from `uv.lock` |
| README "Results" section and human-in-the-loop summary | README, filled after the v6 benchmark |

Plus Swiss and EU law for a public site: an imprint and a privacy policy (revDSG / GDPR).

## Rules for every work package

- Read `PRODUCT.md` and `DESIGN.md` first. Use the tokens in `web/src/styles/tokens.css`; add no new colours or fonts.
- Svelte 5 runes, TypeScript, the patterns of the surrounding code. No new npm dependency.
- Small diffs. No refactors outside the work package. No commits, no pushes.
- WCAG 2.2 AA: keyboard reachable, visible focus, `prefers-reduced-motion` removes motion (not content),
  live regions announce once, not on every tick.
- The site sends no request to a third party: no CDN, no web fonts from Google, no analytics, no cookies.
  `localStorage` only for the language choice, wrapped in try/catch.
- Every route works when loaded directly: nginx answers unknown paths with `index.html`, Vite dev does the same.
- Done means: `pnpm -C web check`, `pnpm -C web test --run`, `pnpm -C web build` and `pnpm -C web size` pass.
  New logic (a parser, a picker, a router branch) gets a small vitest test.
- Never run `make predict`, `make app-up`, notebooks, or anything that writes to BigQuery or MLflow.
- Copy follows PRODUCT.md: honest numbers, sites named as "measurements near this site", no health advice.

## WP1: Routes, footer, legal and method pages

- `web/src/main.ts`: `/map` stays the map. New: `/method`, `/privacy`, `/imprint` mount
  `web/src/pages/Page.svelte` with the matching content component. Anything else is the story.
- `web/src/lib/legal.ts`: one object with the operator's details. The values the owner must fill are marked
  `TODO` (full name, postal address, contact email, log retention in days). Imprint and privacy read only from here.
- `web/src/ui/SiteFooter.svelte`: links to Story, Map, Method, Privacy, Imprint and the source on GitHub. Used on
  the story (below the existing EU-limits note) and on every page. On the map a compact row of the same links sits
  at the bottom of the controls panel (`web/src/ui/Controls.svelte`).
- Method page ("How the model works and where it fails"), consistent with `docs/report/main.tex`
  (Methods, Results, Assumptions, Conclusions) and the README:
  - What it predicts: each chemical on its own from distances to sources, the matrix and the year; the sum over
    the expected panel; the green label with the 80/80 rule.
  - Validation: test = 20% of the stations (seed 42), validation = 10%, no station in two splits; metrics on
    log1p scale. Live numbers: champion version, run name, test RMSE and R² (`/api/meta` `champion`), typical
    factor, green and PFAS rates (`/api/story` `model`).
  - Limits: sampling bias (authorities choose where to sample), labs analyse different chemical lists, distance
    is not proof of source, no hydrology (rivers, groundwater flow), years with few samples.
  - EU AI Act: not a high-risk system (no Annex III use: no safety component, no decisions about people); it is
    an informational tool, so the transparency duty applies: every prediction is labelled as a model output with
    its interval and model version. Not for health or regulatory decisions.
  - Human in the loop: the three points from the table above.
  - Reproduce it: GitHub repository, MLflow at mlflow.darker.dev, the data sources (PFAS Data Hub, Forever
    Pollution Project).
- Privacy page: operator (from `legal.ts`); what the server processes (IP address, time, requested URL including
  the coordinates of a what-if click, user agent) in the access logs of the self-hosted server, retention from
  `legal.ts`, purpose operation and security, legal basis legitimate interest (revDSG; GDPR Art. 6(1)(f)); no
  cookies, no tracking, no third-party requests (fonts and map tiles are self-hosted); `localStorage` holds only
  the language choice; links to GitHub leave the site; rights (access, correction, deletion, objection, complaint
  to the FDPIC or an EU authority). Measurement data contains no personal data.
- Imprint page: operator from `legal.ts`, "Student project of the module DSPRO2 at Lucerne University of Applied
  Sciences and Arts (HSLU)", no health advice, liability for links, data credits (CNRS PFAS Data Hub, Forever
  Pollution Project), map data © OpenStreetMap contributors via Protomaps.
- What-if card: a "Report a wrong prediction" link to
  `https://github.com/D4rkMindz/pfas-trace/issues/new` with `title` and `body` prefilled (coordinates rounded to
  3 decimals, matrix, year, predicted value, interval, model version; no personal data).
- `web/index.html`: `<meta name="description">`, `theme-color`, font preloads (`/fonts/PublicSans.woff2`,
  `/fonts/BarlowCondensed-SemiBold.woff2`, `crossorigin`).

## WP2: Loading spinner

- `web/src/ui/Spinner.svelte`: an accessible spinner (CSS only, slate on land) with a line of text below it that
  changes every 1.6–2.4 s to a random message from a list, never the same one twice in a row. The changing line is
  `aria-hidden`; a static, visually hidden `role="status"` text says what is loading once.
  Reduced motion: the ring does not spin (it pulses opacity or stands still), the messages still change.
- Messages are honest jokes about what the model does, e.g. "Measuring the distance to every airport in France",
  "Asking each chemical on its own", "Guessing which chemicals a lab here would test", "Counting fire-training
  grounds nearby", "Weighing paper mills against metal finishers", "Checking the year", "Adding up the expected
  panel", "Not looking at rivers: the model can't see them".
- Used in: the what-if card while predicting (`WhatIf.svelte`), the inspector while a place loads
  (`Inspector.svelte`), the map while its data loads (`App.svelte`, until the first dots render), and the story
  while it loads (WP3).
- The message picker is a pure function with a vitest test (no immediate repeats).

## WP3: Story motion and interactivity

- Chapters fade and rise in once when they enter the viewport (IntersectionObserver, a class toggle, CSS
  transition with `--dur`/`--ease-out`). Without JS or with reduced motion they are simply visible.
- The big figure number of a chapter counts up from 0 when it enters the viewport (reuse `animate` from
  `web/src/lib/spring.ts`); screen readers get the final value only.
- A thin reading-progress bar at the top of the story (CSS scroll-driven animation, hidden where unsupported).
- The "Explore the map" button prefetches the map chunk on hover/focus and when the browser is idle after the story
  loaded, so the map opens faster.
- The story's loading state uses the WP2 spinner.

## WP4: German and English

- `web/src/lib/i18n.svelte.ts`: `lang` (`'en' | 'de'`) as rune state. Initial value: `?lang=` in the URL, then
  `localStorage`, then `navigator.languages` (`de*` → `de`), else `en`. Setting it saves the choice and sets
  `document.documentElement.lang`. `t(key, ...)` reads `web/src/lib/i18n/en.ts` and `de.ts`; `de.ts` is typed
  `typeof en`, so a missing key fails `pnpm check`.
- Story chapters: `story.ts` keeps the English chapters; `story.de.ts` holds the German ones with the same ids and
  the same live values; a vitest test renders both from one fixture story with no `PLACEHOLDER` left.
- Numbers: `format.ts` takes the language: German uses a decimal comma and `71 %`; thousands stay thin spaces.
- Every UI string in `web/src/ui/*`, `App.svelte`, `Story.svelte` and the pages goes through `t`. Legal and method
  pages exist in both languages. German is Swiss Standard German (ss, never ß).
- A language toggle (EN | DE, `aria-pressed`) in the story header, the footer and the map controls.
- The chapter figures (`/api/story/<id>.svg`) get `?lang=de`: `src/pfas_trace/api/figures.py` and `app.py` take a
  `lang` query parameter with the labels in one dict per language, English by default, with a pytest test.

## WP5: Copy pass

Run the stop-slop skill over every visible text: story chapters (en, de), method, privacy, imprint, spinner
messages, UI labels. Keep every live value and every claim; change wording only.

## WP6: Performance

- Measured first with `pnpm -C web build` and `pnpm -C web size`; budgets stay green.
- nginx gzips the Arrow data (`/api/data/*.arrow`): add its content type to `gzip_types` in
  `docker/web/nginx.conf`.
- Font preloads and map-chunk prefetch (WP1, WP3). No change to the inference path.

## WP7: Design guide

Update `DESIGN.md` (components: spinner, footer, language toggle, pages, report link; motion rules) and
`PRODUCT.md` (language: English and German; the new pages).

## Order

1. In parallel: WP1 + WP6 (one agent), WP2 (one agent), the repo documents (one agent).
2. WP3. 3. WP4 web and WP4 figures (two agents). 4. WP5, then WP7. 5. Full check: `make ui-check`, `make dev`
   in a browser, both languages, phone width.
