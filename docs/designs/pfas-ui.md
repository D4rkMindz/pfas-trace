# PFAS trace UI (pfas.darker.dev)

Status: plan, for review. Decisions in §1 came from a design interview on 2026-11-26 and are settled.
Product truth: `PRODUCT.md`. Visual direction contract: `.impeccable/surfaces/web-src-app-svelte.md`.

The UI tells the project's finding as a story page with static map excerpts (`/`), then hands visitors
the full-screen map (`/map`). It reads live data from BigQuery and runs the MLflow `champion` model for any point a visitor
clicks.

## 1. Decisions

| Topic | Decision |
|---|---|
| Audience | HSLU graders (projector) and the public (phones, cold from a link). English. |
| Mode | Experience: the map is the work and fills every viewport. |
| Story | A plain article at `/`: 9 chapters, each with its text, its figure and a static SVG excerpt of the map built by the API (§8.5). It ends with an "Explore the map" button to the free map at `/map`. A "Skip to the map" link sits at the top. Revised 2026-12-04: scrolling chapters over the live map felt slow and blocked clicks on the map. |
| Numbers | Computed live by `/api/story`. Claims that depend on the data have a guard and fall back to neutral wording. |
| Look | Vigilance map world: 4 levels green/yellow/orange/red, départements as flat fields during the story, dots on the free map, broadcast lower-third captions (§9). |
| Levels (ng/l) | 1 below detection (`pfas_sum` = 0), 2 > 0 and < 100, 3 100 to 500, 4 > 500. ng/kg matrices: level 2 to 4 at the terciles of their detected values, labelled as such. |
| Units | Water matrices (ng/l) by default. Picking sediment, soil, biota or suspended matter switches to the ng/kg scale. Units never share a scale. |
| Dot value | A location's dot shows its latest sample inside the current filter. |
| Data freshness | The API keeps an in-memory snapshot and swaps in a new one when a BigQuery table's `modified` time changes (checked every 60 s). Requests never wait on BigQuery. |
| Predictions | Batch: the `predictor` service writes `pfas_trace.pfas_predictions` when features or the `champion` alias change. Live: `/api/predict` for any clicked point. |
| Model | The MLflow registered model `pfas-trace`, alias `champion`. Reloaded when the alias moves. |
| Point features | DENG's own code (`pfas_import`, Python 3.14), through a new public `FacilityIndex` (§3). |
| Stack | FastAPI in `pfas_trace.api`. Svelte 5 + Vite + TypeScript, MapLibre GL + PMTiles basemap, deck.gl. |
| Hosting | srv67, `pfas.darker.dev`, public. Local: `make app-up`. |
| GCP credentials | Two service accounts (Terraform in DENG). Keys live in 1Password and are read with `op read` at `make app-up`. Locally: your ADC login. |
| Devices, a11y | Desktop-first, fully usable on phones, WCAG 2.2 AA. |
| Performance | Strict budget, §11. |
| Execution | Agents work against local fakes only: parquet storage, sqlite MLflow. They never write to ml.darker.dev or BigQuery. You run the prod runbook (§14). |

Out of scope for v1: accounts, saving places, editing data, other countries, a French translation,
GitHub Actions CI (the repo has none; §11 checks run as step checks and `make ui-check`).

## 2. Architecture

```
26H.DENG (Kestra, TARGET=cloud)                       this repo
  pfas_import load ──► BigQuery pfas_import            predictor (container, loop every 10 min)
                        ├─ pfas_features                 reads pfas_import.*, MLflow champion
                        ├─ pfas_facility_tokens          writes pfas_trace.pfas_predictions
                        └─ pfas_facilities  (new)
                                                       api (FastAPI, uvicorn)
BigQuery pfas_trace (new)                                in-memory Snapshot of all four tables
  └─ pfas_predictions                                    /api/data/*.arrow, /api/story, /api/places/{id},
                                                         /api/predict  (FacilityIndex + champion)
MLflow ml.darker.dev
  registered model pfas-trace @champion                web (nginx)
                                                         built Svelte app, /tiles/france.pmtiles,
                                                         proxies /api to api
```

Three repos change: 26H.DENG (§3, steps D*), this repo (§4 to §12, steps P*), srv67 (§12, steps S*).
They run in that order. The plan for each repo is reviewed and approved separately (§13).

## 3. 26H.DENG changes

Precondition: DENG runs on Python 3.14 (you are doing this bump). This repo then depends on
`pfas-import` as a git dependency pinned to a commit.

### 3.1 FacilityIndex (public API)

New public names in `pfas_import/domain/features.py`:

```python
@dataclass(frozen=True)
class FacilityIndex:
    facilities: pd.DataFrame          # the pfas_facilities table (3.2), sorted, facility_id = row number
    # private: one BallTree per source group, one for all presumptive, one over all facilities
    @classmethod
    def build(cls, facilities: pd.DataFrame) -> "FacilityIndex": ...
    def features(self, points: pd.DataFrame) -> pd.DataFrame: ...
        # points: lat, lon (any index). Returns one row per point with every
        # `<prefix>_distance_min` and `<prefix>_count_<band>km` column of pfas_features, same order.
    def tokens(self, points: pd.DataFrame, location_ids: np.ndarray) -> pd.DataFrame: ...
        # FACILITY_TOKEN_COLUMNS plus `facility_id`, for the K_FACILITIES nearest within MAX_FACILITY_KM.

def facilities_table(mainland_df: pd.DataFrame) -> pd.DataFrame: ...   # 3.2
```

`transform_all` must build its features and tokens through `FacilityIndex`, so a point the UI asks
about gets exactly the numbers a measurement at that point gets. Build the trees once in `build`. A
query for one point must take < 5 ms after `build`.

`TransformOutput` gains `facilities: pd.DataFrame`.

### 3.2 pfas_facilities

One row per facility with valid coordinates in mainland France (the same filter as the features).

| Column | Type | Meaning |
|---|---|---|
| `facility_id` | INT64 | dense 0..n-1 in the sort order of today's `_facilities` (lat, lon, source_group, category, type) |
| `lat`, `lon` | FLOAT64 | coordinates |
| `source_group` | STRING | `producer`, `user` or the tier-2 prefix (token vocabulary) |
| `category` | STRING | `PFAS production facility`, `Known PFAS user`, `Presumptive` |
| `type`, `sector` | STRING | source columns, stripped |
| `name`, `city` | STRING | source columns, nullable |

`pfas_facility_tokens` gains `facility_id` (INT64). `facility_id` and `location_id` are only stable
within one publication, so consumers always join tables of the same publication.

### 3.3 Publication and verification

- `pfas_import transform` writes `last_facilities.parquet` next to `last_facility_tokens.parquet`.
- `pfas_import load` publishes `pfas_facilities` like the tokens (BigQuery and PostgreSQL), in the same
  order rule: features, tokens, facilities, then state.
- `pfas_import verify` checks: unique consecutive `facility_id`, every token `facility_id` exists, the
  token's `source_group`, `category` and `type` equal the facility's, and coordinates are inside the
  mainland box.

### 3.4 Terraform (`infra/`)

- Datasets `pfas_trace` and `pfas_trace_dev` (same location as `pfas_import`, `delete_contents_on_destroy = true`).
- Service account `pfas-ui-reader`: `roles/bigquery.dataViewer` on `pfas_import` and `pfas_trace`,
  `roles/bigquery.readSessionUser` and `roles/bigquery.jobUser` on the project.
- Service account `pfas-predictor`: `roles/bigquery.dataViewer` on `pfas_import`,
  `roles/bigquery.dataEditor` on `pfas_trace` and `pfas_trace_dev`, `roles/bigquery.readSessionUser`
  and `roles/bigquery.jobUser` on the project.
- Outputs: both emails. As with the pipeline account, keys are not created by Terraform. A new make
  target `sa-keys` prints the `gcloud iam service-accounts keys create` commands for you to run (§14).

## 4. Configuration (this repo)

New fields on `pfas_trace.config.Settings` (all overridable by environment):

| Setting | Default | Use |
|---|---|---|
| `PREDICTION_DATASET` | `pfas_trace` | BigQuery dataset of `pfas_predictions` (`pfas_trace_dev` in dev) |
| `MLFLOW_MODEL_NAME` | `pfas-trace` | registered model |
| `MLFLOW_MODEL_ALIAS` | `champion` | alias the API and predictor follow |
| `SNAPSHOT_POLL_SECONDS` | `60` | API freshness check |
| `PREDICTOR_POLL_SECONDS` | `600` | predictor loop |
| `GEO_DIR` | `PROJECT_ROOT / "web/public/geo"` | `departements.geojson`, `communes.json` |

Parquet backend file names (in `DATA_DIR`): `features.parquet`, `facility_tokens.parquet`,
`facilities.parquet`, `predictions.parquet`. `make features` also copies DENG's `last_facilities.parquet`.

## 5. Storage and repositories

- `TableStorage` gains `version(table) -> str` (BigQuery: `modified` in ms; parquet: file mtime in ns)
  and `write_table(table, df)` (BigQuery: load job with `WRITE_TRUNCATE` into the storage's dataset;
  parquet: write to `<name>.partial`, then rename).
- `BigQueryStorage` takes the dataset per instance, so one process can read `pfas_import` and write
  `pfas_trace`. `get_storage(backend, dataset=None)` passes it through.
- New `FacilityRepository` (`pfas_facilities`) and `PredictionRepository` (`pfas_predictions`, read and
  write) in `pfas_trace/repository/`, built like `FacilityTokenRepository`.

### 5.1 pfas_predictions

One row per (`location_id`, `matrix`, `year`) that occurs in `pfas_features`.

| Column | Type | Meaning |
|---|---|---|
| `location_id` | INT64 | join key of the same DENG publication |
| `matrix` | STRING | sample matrix |
| `year` | INT64 | sample year |
| `prediction` | FLOAT64 | model output, log1p scale |
| `value` | FLOAT64 | `expm1(prediction)`, in the matrix's unit |
| `low`, `high` | FLOAT64 | 80% interval in the unit (§6.3) |
| `p_nonzero` | FLOAT64 | detection probability, null for models without a hurdle head |
| `model_version` | STRING | registered model version |
| `features_version` | STRING | `version("pfas_features")` the run scored |

## 6. Serving model (`pfas_trace/model/serving.py`)

The training notebooks build model inputs in notebook code. Serving needs one function that turns
feature rows and tokens into model inputs, for every model family that can become champion.
Nothing gets retrained.

### 6.1 Loading

`Champion.load(name, alias) -> Champion`: resolve the alias to a model version and its `run_id`,
load the model (`mlflow.pytorch` or `mlflow.sklearn`), every `preprocessing/*.joblib` artifact of the
run, and `evaluation/test_predictions.parquet`. `Champion.version` is the model version.

### 6.2 Families

Detected from the run's preprocessing artifact names:

| Preprocessors | Family | Inputs (same order as the notebook) |
|---|---|---|
| none, sklearn model | `sklearn` | `frame[model input names]` from the model signature. A `matrix` input is unsupported: raise `UnsupportedChampion` (its categories are not logged). |
| `features` | `simple_cnn` (02) | `features.transform(frame[feature columns])` |
| `source_grid`, `matrix_encoder` | `source_grid` (03) | `column_stack(source_grid.transform(frame[GRID]), matrix_encoder.transform(frame.matrix))` |
| `source_grid`, `matrix_encoder`, `context` | `source_grid_context` (03 `+year`, 04) | the above plus `context.transform(frame[["year"]].astype("float64"))` |
| `facility_tokens`, `matrix_encoder`, `context` | `facility_tokens` (05) | `column_stack(facility_tokens.transform(frame.location_id, tokens), matrix_encoder…, context…)` |

`GRID` comes from `preprocessing.source_grid_columns(feature_columns)`. Everything is cast to float32.

### 6.3 Predict

`Champion.predict(frame, tokens) -> pd.DataFrame` with `prediction`, `value`, `low`, `high`,
`p_nonzero`, and `attention` (list of floats per row, only for transformer families, from
`cls_attention`). Batches of 8192 rows, CPU, `torch.no_grad()`, `model.eval()`.

Interval: the run's test residuals are `residual = y_pred - y_true` (log1p scale). For the row's
matrix (falling back to all matrices when a matrix has < 50 test rows), `low = expm1(prediction - q90)`
and `high = expm1(prediction - q10)`, clipped at 0.

### 6.4 Parity check

`pfas-trace serving-check <run_id>` rebuilds the inputs of the run's logged test rows from the current
features and compares the predictions with `test_predictions.parquet` (max abs difference < 1e-4 on
the log1p scale). You run it against ml.darker.dev before setting the alias (§14). The unit tests do
the same against runs trained on fake data in sqlite MLflow.

## 7. Predictor (`pfas_trace/predict.py`)

- `score_all(features, tokens, champion) -> DataFrame` (5.1): unique (`location_id`, `matrix`, `year`)
  rows of the features, scored in batches.
- `pfas-trace predict` scores once and writes `pfas_predictions`. `pfas-trace predict --watch` loops every
  `PREDICTOR_POLL_SECONDS` and scores when `version("pfas_features")` differs from the table's
  `features_version`, or the alias points at a different `model_version` than the table holds. A failed
  round logs the error and retries next round, and never writes a partial table.
- `pfas_trace.main` becomes a small argparse CLI with the subcommands `predict`, `serving-check`, `api`.

## 8. API (`pfas_trace/api/`)

### 8.1 Snapshot

`Snapshot` is an immutable bundle built from the four tables, the département polygons, the
`Champion` and a `FacilityIndex`:

- `locations`: one row per `location_id`: `lon`, `lat` (float32), `dept` (uint8 index into the 96
  mainland départements, from `matplotlib.path.Path.contains_points` on `departements.geojson`; 255 = none), `name`, `city`.
- `samples`: one row per measurement, sorted by (`location_id`, `date`): `location` (uint32),
  `day` (int32, days since 1970-01-01), `matrix` (uint8 dictionary code), `value` (float32,
  `pfas_sum`), `predicted` (float32 from `pfas_predictions`, NaN when missing).
- `facilities`: `facility_id`, `lon`, `lat`, `class` (uint8: 0 producer, 1 known user, 2 presumptive),
  `group` (uint8 dictionary code of `source_group`).
- Encoded once per snapshot: three Arrow IPC streams, gzip level 6, plus an ETag (hash of the table
  versions and model version).

`SnapshotStore` builds the first snapshot at startup (the API reports `503 starting` until then), then
polls every `SNAPSHOT_POLL_SECONDS` and swaps the reference atomically when a version changed. A failed
rebuild keeps the old snapshot and logs the error.

### 8.2 Endpoints

All responses carry `ETag`. Arrow responses: `Content-Type: application/vnd.apache.arrow.stream`,
`Content-Encoding: gzip`, `Cache-Control: no-cache`, 304 on `If-None-Match`.

| Endpoint | Returns |
|---|---|
| `GET /api/health` | `{"status": "ok" or "starting", "versions": {...}}` |
| `GET /api/data/locations.arrow`, `samples.arrow`, `facilities.arrow` | 8.1 |
| `GET /api/meta` | matrix dictionary with unit and unit group (`water` / `solid`), source group dictionary with labels, département codes and names, level thresholds (water fixed, solid terciles computed), champion `{version, run_name, family, test_rmse, test_r2}` |
| `GET /api/story` | §8.3 |
| `GET /api/story/{chapter}.svg` | the chapter's figure (§8.5), `image/svg+xml`, gzip; 404 for a chapter without one |
| `GET /api/places/{location_id}` | name, city, département, all samples (date, matrix, value, unit, level, predicted), 5 nearest facilities (id, name, city, category, type, source_group, distance_km) |
| `GET /api/predict?lat=&lon=&matrix=&year=` | §8.4 |
| `GET /api/facilities/{facility_id}` | facility row plus the count and median of water samples within 5 km |

Validation: `lat`/`lon` must lie inside a mainland département polygon (else 422 `outside`), `matrix`
must be in the dictionary, `year` must be an integer from 2010 to the current year. Unknown ids give
404. No endpoint writes.

### 8.3 /api/story

One JSON object, every number computed from the snapshot. Water matrices only unless stated.

| Key | Content |
|---|---|
| `places` | locations with any sample, first and last year, samples total |
| `below_detection` | share of samples with `pfas_sum` = 0 |
| `matrices` | samples per matrix (all matrices) |
| `sources` | facility counts per class and per source group |
| `distance` | for the bands ≤5, 5 to 25, 25 to 50, >50 km (distance to the nearest producer or known user): samples, detection share, median |
| `years` | per year: samples, detection share |
| `hotspot` | the production facility with the highest median water sample within 5 km and ≥ 20 samples: facility id, name, city, lon/lat, median, samples |
| `model` | champion test R², RMSE, the multiplicative typical error `exp(rmse)`, share of test rows whose predicted level differs from the measured level |
| `departements` | per département: samples, the four level shares, and `level`: the highest level that at least 10% of its samples reach |
| `guards` | booleans the copy uses: `near_higher` (detection share ≤5 km > share >50 km by ≥ 5 points), `detection_rising` (last full year share > first year share) |

### 8.4 /api/predict

1. Look up an LRU cache (512 entries) keyed by (lat, lon rounded to 4 decimals, matrix, year).
2. `FacilityIndex.features` and `.tokens` for the point (`location_id` = -1).
3. `Champion.predict`, in a thread pool so the event loop stays free.

Response: `level`, `value`, `low`, `high`, `unit`, `p_nonzero`, `nearest` (the 5 nearest facilities as
in `/api/places`), `attention` (when present: share per token for the 32 nearest, with facility ids),
`model_version`. Budget: < 300 ms end to end on srv67.

### 8.5 Story figures (`pfas_trace/api/figures.py`)

The API draws one SVG per chapter from the snapshot and the story body, right after the story, each time
a new snapshot is swapped in (at startup and after every pipeline run), and never per request. Until
both exist, `/api/story` and the figures answer 503 `starting`, which the client retries. If drawing
fails, the story still goes out and the figures answer 503.

- Projection: equirectangular, x scaled by cos 46.5°. Context: département outlines, Natural Earth
  rivers (`rivers.geojson`, `make geo`) clipped to the land, eight cities.
- Places are drawn as 10 km cells, each at the highest level that at least 10% of its samples reach
  (the département rule, `story.REACH`). A cell is faded unless at least 10% of its samples stand out.
- c1 départements by level · c2 cells, faded where nothing was detected · c3 surface, ground and
  drinking water side by side · c4 facilities by class · c5 detection share bars per distance band and
  the 5/25/50 km rings around the hotspot (or the first producer) · c6 samples per year with the
  detection share · c7 15 km around the hotspot, absent without one · c8 cells, solid where the model
  missed by more than its typical factor · c9 no figure.
- Text uses a system sans: an SVG in `<img>` cannot load the page's web fonts.

## 9. Visual direction

The contract in `.impeccable/surfaces/web-src-app-svelte.md` binds every UI step. Agents doing UI
steps load the `impeccable` skill, read its `reference/craft-floor.md` before editing, and never copy
the contract text into source files or the bundle. In short:

- Pale sea-grey ground, land a shade lighter, départements as flat fields with 1 px white borders.
- Four levels in vigilance green, yellow, orange and red, tuned to a strict lightness ramp and always
  paired with the level number 1 to 4, so they read in greyscale and for colour-blind visitors.
- Story page: chapter title in the caption face, the chapter figure as a large number, text, then the
  map excerpt. Free map legend: four swatches, top right. Facilities: small slate pictograms by class.
- A year ruler along the bottom edge with every year from first to last.
- One shared spring for every changing number on the map. The inspector unfolds from
  the clicked dot and folds back into it. A clicked point shows its pending ring before the answer.
- Faces: picked at P10 under craft-floor rules (a workhorse sans for UI, a broadcast caption
  register), self-hosted woff2, `font-display: swap`.

### 9.1 Chapters

Copy follows stop-slop: active voice, no em dashes, no adverbs. `{…}` are `/api/story` values.
Percentages are whole numbers, counts use thin-space thousands. Each chapter makes one focal move.

| # | Excerpt (§8.5) | Copy |
|---|---|---|
| 1 | Flat-coloured départements at France zoom, no dots | Between {first_year} and {last_year}, labs tested {places} places in mainland France for PFAS. They took {samples} samples. |
| 2 | Dots coloured by level, green ones dimmed | {below_detection}% of those samples showed no PFAS above the lab's detection limit. Green means a lab looked and found nothing it could measure. |
| 3 | Dots filtered per matrix in turn (surface, ground, drinking) | Most samples come from rivers and lakes ({surface}) and from groundwater ({ground}). Drinking water accounts for {drinking}. Soil, sediment and fish are measured in ng/kg, so they get a scale of their own. |
| 4 | Facilities appear by class over the départements | The data lists {producers} PFAS production sites, {users} known PFAS users and {presumptive} sites where PFAS use is likely: airports, fire training grounds, metal finishing, waste sites. |
| 5 | Bands of 5, 25 and 50 km around producers and users, plus a 4-bar detection chart | `near_higher`: Within 5 km of a producer or known user, labs detected PFAS in {d5}% of samples. Beyond 50 km, that drops to {d50}%. Otherwise: Labs detected PFAS in {d5}% of samples within 5 km of a producer or known user and in {d50}% beyond 50 km. |
| 6 | Year ruler animates, dots by year | Labs took {n_first} samples in {first_year} and {n_peak} in {peak_year}. More testing finds more PFAS, so watch the share: {s_first}% detected in {first_year}, {s_last}% in {last_full_year}. (`detection_rising` false: the second sentence reads "The share of detections went from {s_first}% to {s_last}%.") |
| 7 | Camera flies to the hotspot facility | Around {facility_name} in {city}, the median water sample within 5 km measured {median} ng/l. These are measurements near the site. Proving where PFAS came from takes more than distance. |
| 8 | Dots coloured by model error | Our model predicts a sample's PFAS level from the industry around it. On places it never saw in training, it explains {r2}% of the variation. A typical prediction is off by a factor of {factor}. The outlined dots show where it got the level wrong. |
| 9 | Département fields fade (off), free-map controls slide in | Your turn. Click anywhere in France to see the nearest PFAS sources and what the model expects there. Click a dot to see what labs measured. |

The map-state column above is the original design. The excerpts now follow §8.5. Chapter 8 says
"solid cells" and chapter 9 says "Open the map and click anywhere…". The free map legend says:
"Colour: the highest level found in at least 1 in 10 samples."

Footnote (chapter 2 and the legend's info button): "Levels 3 and 4 start at the EU drinking-water limits:
100 ng/l for the sum of 20 PFAS and 500 ng/l for total PFAS (Directive (EU) 2020/2184, in force from
12 January 2026). A lab's PFAS sum can include other compounds. This map gives no official health
advice. Sources: Forever Pollution Project, CNRS PFAS Data Hub."

## 10. Frontend (`web/`)

### 10.1 Stack and layout

Vite, Svelte 5 (runes), TypeScript strict. Exact pinned versions. Dependencies: `maplibre-gl`,
`pmtiles`, `@protomaps/basemaps`, `@deck.gl/core`, `@deck.gl/layers`, `@deck.gl/extensions`,
`@deck.gl/mapbox`, `apache-arrow`. Dev: `vitest`, `@playwright/test`, `@axe-core/playwright`, `svelte-check`.

```
web/
  index.html, vite.config.ts, tsconfig.json, package.json, pnpm-lock.yaml
  public/geo/departements.geojson, communes.json        (make geo, committed)
  public/glyphs/…                                       (make glyphs, committed)
  public/fonts/…
  src/main.ts               `/map` loads App.svelte (lazily, with MapLibre), anything else Story.svelte
  src/Story.svelte          the story page: /api/story text and /api/story/<id>.svg figures
  src/App.svelte            the free map
  src/lib/api.ts            fetch + Arrow decode into typed arrays, ETag revalidation
  src/lib/levels.ts         thresholds and level functions (unit tests)
  src/lib/story.ts          chapter config: copy templates, guards, figures, alt text
  src/lib/format.ts         numbers, units, thin-space thousands (unit tests)
  src/lib/spring.ts         the shared spring
  src/workers/filter.ts     latest-sample-in-filter per location (unit tests)
  src/map/Map.svelte        MapLibre + PMTiles + deck MapboxOverlay (interleaved)
  src/map/style.ts          vigilance basemap style from @protomaps/basemaps layers
  src/map/layers.ts         deck layers: locations, facilities, pending ring
  src/ui/…                  Legend, YearRuler, Controls, Search, Inspector, WhatIf
  tests/e2e/…               Playwright (§11)
```

### 10.2 Data flow

1. The story page loads `/api/story` and the figures only. The map page loads `/api/meta`,
   `/api/story` (year range, typical error) and `locations.arrow` in parallel.
2. `samples.arrow` and `facilities.arrow` follow and are transferred to the worker as ArrayBuffers.
3. The worker computes per location the latest sample in the filter (matrix set, year range), its
   level and the colour-mode value (measured, predicted, or error = log1p(measured) − log1p(predicted)),
   and returns typed arrays. Budget: < 30 ms for all samples.
4. deck.gl attributes are binary (`data.attributes`), never arrays of JS objects. Filters that only
   hide points use `DataFilterExtension` on the GPU.
5. Revalidation: every 5 minutes and on window focus, `If-None-Match` requests. A new ETag swaps the data
   without moving the camera.

### 10.3 Story page

`/` is a plain article, with no map library and no Arrow data. Each chapter is a section `#c1`…`#c9`
(native anchors), with its text and its figure next to each other. Wide figures (c3, c5, c6) sit under
the text and scroll sideways on phones. The old `/#map` link redirects to `/map`.

### 10.4 Free map (`/map`)

A "Back to the story" link sits top left.

Controls: a matrix switch (water group by default, unit-aware), a year range brush on the year ruler,
facility class toggles, colour mode (measured / predicted / error, error on a diverging scale with its
own legend), and commune search (lazy-loaded `communes.json`, accent-insensitive prefix match, flies to
the commune).

- Click on a location dot: the inspector unfolds from the dot. It shows name, city, département, a
  small timeline of samples by level, and measured vs predicted for the latest sample. Every value
  follows the label grid: place, matrix, value + unit in tabular figures, date. Below that, the 5
  nearest facilities.
- Click anywhere else in mainland France: the what-if card. A pending ring appears at once, then
  `/api/predict` fills in: predicted level and value with the 80% interval, detection probability, the
  5 nearest facilities with distances, and attention bars when the champion has them. The card uses
  the selected matrix (default surface water) and the latest year. Outside France: "Pick a point inside
  mainland France."
- Errors, loading and empty states have their own copy. A failed request shows what failed and a retry.

### 10.5 Mobile

Below 720 px controls collapse into one sheet, and the
inspector and what-if card open as bottom sheets. Touch targets are ≥ 44 px.

## 11. Quality budgets and checks

| Budget | Limit | Check |
|---|---|---|
| Map interactive, cold load, desktop, 50 Mbit/s, 20 ms RTT | < 1.5 s | Playwright with throttling against `vite preview` + fixture API |
| App JS without the map chunk (maplibre, deck.gl) | < 150 kB gzip | `web/scripts/size.mjs` |
| Filter change → repaint | < 16 ms GPU path, < 50 ms worker path | Playwright `performance.measure` marks |
| Pan/zoom with all dots | ≥ 55 fps median over a 3 s scripted pan | Playwright rAF sampler (Chromium) |
| Inspector open | < 100 ms after click (data in memory) | Playwright marks |
| `/api/predict` | < 300 ms p95 local | pytest timing test with the fixture snapshot |
| Accessibility | 0 axe violations (WCAG 2.2 AA tags) on story, free map, inspector, what-if | `@axe-core/playwright` |

The fixture API is a tiny FastAPI app that runs the real API code on a synthetic snapshot, generated by
`tests/fixtures/make_snapshot.py`: 2,000 locations, 40,000 samples, 300 facilities, a tiny trained
champion in sqlite MLflow. `make ui-check` runs svelte-check, vitest, the size check and the Playwright
suite. `make test` keeps running pytest.

## 12. Deployment

### 12.1 This repo

- `docker/api/Dockerfile`: `ghcr.io/astral-sh/uv:python3.14-bookworm-slim`, CPU torch,
  `uv sync --frozen --no-dev`. One image, two services: `api`
  (`uvicorn pfas_trace.api.app:app --host 0.0.0.0 --port 8000`) and `predictor` (`pfas-trace predict --watch`).
- `docker/web/Dockerfile`: node build stage (`pnpm build`), then `nginx` with `docker/web/nginx.conf`:
  gzip for text, `Cache-Control: public, max-age=31536000, immutable` for hashed assets,
  `no-cache` for `index.html`, `/api/` proxied to `api:8000` with
  `limit_req` 5 r/s burst 20 per IP on `/api/predict`, `/tiles/` served from the mounted PMTiles with
  range requests, a strict CSP (self only, `worker-src blob: 'self'`).
- `docker-compose.app.yml`: `api`, `predictor`, `web`. `web` joins the external network `edge` on
  srv67 (container name `pfas-web`) and publishes `127.0.0.1:8080` locally. GCP key files mount
  read-only from `appdata/` (`/srv/appdata/pfas` on srv67), the PMTiles from `appdata/tiles/`.
- Make targets: `app-up`, `app-down`, `predict`, `geo`, `glyphs`, `tiles`, `ui-check`. `app-up` runs
  `op read` for the two keys when `OP_SERVICE_ACCOUNT_TOKEN` is set (srv67), and uses ADC otherwise.
- `make tiles` runs `pmtiles extract` on a Protomaps daily build with the bbox `-5.5,41.2,9.8,51.2`
  and `--maxzoom=13` into `appdata/tiles/france.pmtiles`. Not committed.

### 12.2 srv67

In `services.yml`:

```yaml
pfas:
  repo: D4rkMindz/pfas-trace
  setup: make app-up
  env:
    APPDATA: /srv/appdata/pfas
    MLFLOW_TRACKING_URI: http://mlflow:5000
    FEATURE_STORAGE: bigquery
    PREDICTION_DATASET: pfas_trace
  domains:
    pfas.darker.dev: { to: pfas-web:80 }
```

Plus the `apply.env` line for the deploy key (`docs/app-repos.md`). The 1Password items
`pfas-gcp-reader` and `pfas-gcp-predictor` (field `credential`, the JSON key) are yours to create.

## 13. Steps

Each step is one commit, done by a unicorn agent in the repo shown. `haiku` steps run on tier `low`, `sonnet` steps on tier `mid`. A step's agent
sees this document, `PRODUCT.md`, the surface brief for UI steps, and the repo. It may change only the
listed paths. Every check must pass before the next step starts. `haiku` gets mechanical work,
`sonnet` everything else.

### 26H.DENG

**D1 FacilityIndex** (sonnet, risk high). §3.1, §3.2. Files: `src/pfas_import/domain/features.py`,
`test/test_facility_index.py`, `test/test_facility_tokens.py`, `test/test_transform.py`. Refactor
`_add_source_features` and `_facility_tokens` to use one `FacilityIndex`; add `facilities_table`,
`facility_id` on tokens, `TransformOutput.facilities`. Tests: `transform_all` output is unchanged on
the existing fixtures apart from the new column; `FacilityIndex.features/tokens` for the fixture
locations equal `transform_all`'s rows; one point query < 5 ms after build.
Checks: `make lint-ci`, `make test`.

**D2 Publish facilities** (sonnet). §3.3. Files: `src/pfas_import/pipeline/*.py`,
`src/pfas_import/repository/*.py`, `src/pfas_import/verification/**`, `src/pfas_import/cli.py`, `test/**`,
`docs/feature-parity.md`. Checks: `make lint-ci`, `make test`.

**D3 Terraform** (haiku). §3.4. Files: `infra/*.tf`, `Makefile`, `README.md`.
Checks: `terraform -chdir=infra fmt -check`, `terraform -chdir=infra init -backend=false && terraform -chdir=infra validate`.

### pfas-trace (this repo)

**P1 Dependencies and settings** (haiku). §4. Files: `pyproject.toml`, `uv.lock`,
`src/pfas_trace/config.py`, `.env.template`, `Makefile`, `tests/test_config.py`. Add `fastapi`,
`uvicorn[standard]`, `pfas-import` (git, pinned to the D2 commit), dev `httpx`. `make features` also copies
`last_facilities.parquet`. Checks: `uv lock --check`, `make test`.

**P2 Storage and repositories** (sonnet). §5. Files: `src/pfas_trace/storage/*.py`,
`src/pfas_trace/repository/*.py`, `tests/test_repository.py`, `tests/test_storage.py`. BigQuery code
is tested with a fake client (no network). Checks: `make test`.

**P3 Serving** (sonnet, risk high). §6. Files: `src/pfas_trace/model/serving.py`,
`src/pfas_trace/model/__init__.py`, `tests/test_serving.py`, `tests/helpers.py`. Tests train one
tiny model per family with `fit_and_log` (or sklearn) into sqlite MLflow, register it, set the alias,
load it with `Champion.load`, and require `predict` to equal the logged test predictions (< 1e-4).
Checks: `make test`.

**P4 Predictor and CLI** (sonnet). §7, §6.4. Files: `src/pfas_trace/predict.py`,
`src/pfas_trace/__init__.py`, `tests/test_predict.py`. Checks: `make test`, `uv run pfas-trace --help`.

**P5 Snapshot** (sonnet, risk high). §8.1. Files: `src/pfas_trace/api/__init__.py`,
`src/pfas_trace/api/snapshot.py`, `tests/api/test_snapshot.py`, `tests/fixtures/make_snapshot.py`.
The fixture generator writes synthetic parquet tables, a département file and a sqlite champion into a
temp dir, and P6 to P16 reuse it. Checks: `make test`.

**P6 Story statistics** (sonnet). §8.3. Files: `src/pfas_trace/api/story.py`,
`tests/api/test_story.py`. Each key has a test with hand-computed values on a 20-row frame, including
both guard outcomes. Checks: `make test`.

**P7 API app** (sonnet). §8.2, §8.4. Files: `src/pfas_trace/api/app.py`, `tests/api/test_app.py`.
Tests use `TestClient` on the fixture: ETag/304, gzip, validation errors, `outside`, 404s, predict
p95 < 300 ms over 50 random points, the 503 during startup. Checks: `make test`.

**P8 Geo assets** (haiku). §10.1. Files: `scripts/geo.py`, `web/public/geo/**`, `web/public/glyphs/**`,
`Makefile`, `README.md`. Downloads: départements simplified GeoJSON (github.com/gregoiredavid/france-geojson,
`departements-version-simplifiee.geojson`, Licence Ouverte), communes from
`https://geo.api.gouv.fr/communes?fields=nom,code,centre,codeDepartement&format=json` reduced to
`[[name, lon, lat, dept]]` for the 96 mainland départements, Protomaps glyphs for the two chosen font
stacks. Check: `uv run python scripts/geo.py --verify` (96 départements, > 34,000 communes, glyph ranges present).

**P9 Web scaffold** (sonnet). §10.1. Files: `web/**` except `web/public/geo/**`, plus `Makefile`.
App shell with the map container, API client with Arrow decoding, a Vite dev proxy for `/api` (to
`localhost:8000`) and `/tiles` (from `appdata/tiles/`), pinned versions, `pnpm-lock.yaml`.
Checks: `pnpm -C web install --frozen-lockfile && pnpm -C web check && pnpm -C web test --run && pnpm -C web build`.

**P10 World foundations** (sonnet). §9. Files: `web/src/styles/**`, `web/public/fonts/**`,
`web/src/ui/Legend.svelte`, `web/src/ui/LowerThird.svelte`, `web/src/ui/YearRuler.svelte`,
`web/src/lib/levels.ts`, `web/src/lib/spring.ts`, `web/src/lib/format.ts`, `web/src/**/*.test.ts`.
Load the `impeccable` skill and read `reference/craft-floor.md` first. Tokens as CSS custom properties
on `:root`, faces self-hosted, the level ramp checked for lightness order and contrast in a unit test.
Checks: the P9 checks.

**P11 Map core** (sonnet, risk high). §10.2, §9. Files: `web/src/map/**`, `web/src/workers/**`,
`web/src/lib/api.ts`, `web/src/**/*.test.ts`. Basemap style, PMTiles protocol, deck overlay,
binary attributes, worker. Checks: the P9 checks, plus the worker unit test on 40,000 samples < 30 ms.

**P12 Story** (sonnet). §9.1, §10.3. Files: `web/src/lib/story.ts`, `web/src/ui/Story*.svelte`,
`web/src/ui/SkipLink.svelte`, `web/src/App.svelte`, `web/src/**/*.test.ts`. Load `stop-slop`. Templates
are rendered from `/api/story`, guards pick the wording, and unit tests cover each template with
fixture values and both guard outcomes. Checks: the P9 checks.

**P13 Free map controls** (sonnet). §10.4. Files: `web/src/ui/Controls*.svelte`,
`web/src/ui/Search.svelte`, `web/src/map/layers.ts`, `web/src/App.svelte`, `web/src/**/*.test.ts`.
Checks: the P9 checks.

**P14 Inspector and what-if** (sonnet). §10.4, §8.4. Files: `web/src/ui/Inspector.svelte`,
`web/src/ui/WhatIf.svelte`, `web/src/map/layers.ts`, `web/src/App.svelte`, `web/src/**/*.test.ts`.
Checks: the P9 checks.

**P15 Mobile and keyboard** (sonnet). §10.5, §1 a11y. Files: `web/src/**`. Keyboard: Tab order through
skip link, chapters and controls. On the map, arrows pan, `+`/`-` zoom, Enter acts on the crosshair
centre, Escape closes cards. Every chapter figure has a text equivalent. Checks: the P9 checks.

**P16 End-to-end and budgets** (sonnet). §11. Files: `web/tests/e2e/**`, `web/playwright.config.ts`,
`web/scripts/size.mjs`, `tests/fixtures/serve_fixture.py`, `Makefile`. Checks: `make ui-check`.

**P17 Containers** (haiku). §12.1. Files: `docker/api/**`, `docker/web/**`, `docker-compose.app.yml`,
`Makefile`, `.dockerignore`, `.gitignore`. Checks: `docker compose -f docker-compose.app.yml config -q`,
`docker build -f docker/web/Dockerfile .`, `docker build -f docker/api/Dockerfile .`.

**P18 Docs** (haiku). Files: `README.md`. Sections: UI, local dev, `make` targets, runbook link. Load
`stop-slop`. Check: `grep -q "make app-up" README.md`.

**P19 Finish review** (orchestrator). Runs the `impeccable-finish-reviewer` agent against the contract,
fixes its ordered list (sonnet), then the `impeccable-documenter` writes `DESIGN.md`. Check:
`make ui-check`, `DESIGN.md` exists.

### srv67

**S1 Service entry** (haiku). §12.2. Files: `services.yml`, `apply.env`. Checks: `make test`, `make lint`.

## 14. Prod runbook (you)

1. DENG on 3.14 merged. D1 to D3 merged. `terraform -chdir=infra apply`. Create keys with
   `make sa-keys` and store them in 1Password as `pfas-gcp-reader` and `pfas-gcp-predictor`.
2. Republish with DENG `TARGET=cloud` so BigQuery has `year`, `location_id`, tokens and facilities.
3. Pick the champion run (best test RMSE). Run `uv run pfas-trace serving-check <run_id>` against
   ml.darker.dev, then register and alias it:
   `mlflow.register_model("runs:/<run_id>/model", "pfas-trace")` and
   `MlflowClient().set_registered_model_alias("pfas-trace", "champion", <version>)`.
4. `make predict` with `PREDICTION_DATASET=pfas_trace` and the predictor key.
5. On srv67: `make tiles` once into `/srv/appdata/pfas/tiles/`.
6. Sign and push pfas-trace, commit S1 signed, run `make apply` from the Mac once.
7. Check https://pfas.darker.dev: story numbers match `/api/story`, and a click in Lyon predicts within 300 ms.

## 15. Risks

| Risk | Mitigation |
|---|---|
| The DENG 3.14 bump fails in Kestra | You own it. If it slips, D1 to D3 wait and P1 pins the last 3.14-compatible commit. |
| Champion is a sklearn model with `matrix` | `UnsupportedChampion` at load, the API reports it in `/api/health`, and the predictor keeps the last table. |
| `samples.arrow` grows past the load budget | Measured in P16. Fallback: drop `predicted` from the first load and fetch it per filter. |
| Tiles at z13 too large for srv67 storage | `--maxzoom=12`, checked in step 5 of the runbook. |
| Department level rule misread | The legend states it in one sentence, and the inspector shows raw samples. |
