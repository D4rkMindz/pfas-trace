# PFAS trace

PFAS are released into the environment through a few key industrial processes and pose a serious health risk to the 
public.

It is difficult to convey the extent of the problem on an individual level. Therefore this project aims to find an 
abstract correlation between the PFAS measurements and the surrounding industries.

## Research Question

Can proximity to different industrial sectors explain spatial variation in PFAS concentrations and PFAS composition in 
French environmental measurements?

## Data description

Early 2023, the [Forever Pollution Project](https://foreverpollution.eu/) showed that nearly 23,000 sites all over Europe are contaminated by the 
forever chemicals PFAS. This unique collaborative cross-border and cross-field investigation by 16 European newsrooms 
revealed an additional 21,500 presumptive contamination sites due to current or past industrial activity. PFAS
contamination spreads all over Europe.

In January 2024, the [Centre national de la recherche scientifique](https://www.cnrs.fr/) (CNRS) compiled a large dataset based on the Forever 
Pollution Project’s data containing all available PFAS measurements across Europe. This dataset was visualized using a
map in the [PFAS Data Hub](https://pdh.cnrs.fr/) (PDH) project. The creation of the dataset is documented on the 
[PDH data processing page](https://pdh.cnrs.fr/en/data_doc/).

This data source can be retrieved and used for scientific purposes.

# Setup

First, copy ``/.env.template`` to ``/.env``
Then adjust the values in it according to the documentation inside

# Infrastructure
The infrastructure is managed using docker compose. Spin it up for the first time using [make](https://www.gnu.org/software/make/):

```bash
make build
```

_or alternatively copy the command from the @docker line below_ `build:` _in the file `./Makefile`_

After building once, the infrastructure can be run using 

```bash
make up
```

Stopping the containers while keeping the data volumes can be done with this command:

```bash
make down
```

## MLflow

> [!Note]
> The MLflow experiments are publicly available from 11.12.2026 on [mlflow.darker.dev](https://mlflow.darker.dev)

[MLflow](https://mlflow.org/) is an experiment tracking tool for model development. PFAS trace uses it locally (for now)
to track the results and progress of different models.
To persist experiments, the data is stored in a [PostgreSQL](https://www.postgresql.org/) database locally in a docker 
container.

The MLflow UI is available on [localhost:5050](http://localhost:5050).

All model runs go to the experiment `MLFLOW_EXPERIMENT` (default `pfas-sum`) on `MLFLOW_TRACKING_URI`
(default `http://localhost:5050`). Both are read from the environment or `.env`; environment variables win.

## Jupyter Lab
[jupyter](https://jupyter.org/) notebooks allow to run code in cells. Those notebooks can be found in `notebooks/`. 
Some notebooks require the project dependencies, therefore you can run the jupyter lab server with the project virtual
enviornment by using

```bash
make lab
```

_This command starts a jupyter lab server on port_ `8989` _with a password to allow connecting IDEs like pycharm to it.
The password is only used in dev and must be hardcoded into the makefile, therefore it is documented there. You can 
always generate a new password by following the instructions there._

### Running the pipeline

The setup of the jupyter lab will also open the lab instance in your browser. To run the preprocessing pipeline, please run
the notebooks in `notebooks/preprocessing/` in order of their prefix.

## Feature data

The features are extracted by the 26H.DENG pipeline (package `pfas_import`) only; this project has no
transform of its own. DENG produces two tables, described in its `docs/feature-parity.md`:

- `pfas_features`: one row per measurement, with the distance and band counts per source group, `year` and
  `location_id`
- `pfas_facility_tokens`: the 32 nearest facilities within 100 km of every measurement location (one row per
  `location_id` and `rank`), the input of `FacilityTransformer`

Training and evaluation code reads them through `FeatureRepository` and `FacilityTokenRepository`, from one of
two backends:

- `parquet` (default): `data/features.parquet` and `data/facility_tokens.parquet`, the DENG import files copied
  by `make features`
- `bigquery`: the tables in dataset `pfas_import` of the GCP project `pfas-trace`, published by
  `pfas_import load` (DENG with `TARGET=cloud`)

`make features` runs `pfas_import extract` and `pfas_import transform` in the DENG checkout (`DENG_DIR`, default
`../../ai/26H.DENG`) with the local object store and copies the import files (features, facility tokens,
facilities) to `data/`. DENG keeps its ingestion state in PostgreSQL, so `make features` first starts DENG's
`pi-postgres` container:

```bash
make features DENG_DIR=../../ai/26H.DENG-pfas-ui
```

Set `FEATURE_STORAGE` in `.env`, or pass the backend explicitly:

```python
from pfas_trace.repository.features import FeatureRepository

features = FeatureRepository.from_settings("bigquery")
split = features.train_test(matrix="Groundwater")   # no location in both train and test
X_train = split.train[features.feature_columns()]
```

BigQuery uses your Google account. Log in once with

```bash
gcloud auth application-default login
```

The first full read downloads a table (the feature table has about 730,000 rows by 92 columns) and caches it in
`data/bigquery/`.
Later reads use the cache until 26H.DENG republishes the table. Set `BIGQUERY_CACHE=false` to always download.

## Training notebooks

The notebooks in `notebooks/training/` are the model iterations. All of them log to the same MLflow experiment and
use the same station split (test: 20% of the stations, seed 42), with metrics on the `log1p(pfas_sum)` scale:

| Notebook | Iteration | Runs |
|---|---|---|
| `01_Baseline.ipynb` | 0 | `dummy-mean`, `hist-gradient-boosting`, `hist-gradient-boosting+matrix`, `hist-gradient-boosting+context`, `hist-gradient-boosting+matrix+context` |
| `02_CNN.ipynb` | 1 | `simple-1d-cnn` (`Simple1DCNN`: the 140 features as one 1D sequence), `simple-1d-cnn+context` |
| `03_OptimizedCNN.ipynb` | 2 | `optimized-cnn` (`OptimizedCNN`: source-grid CNN shaped by the data review in the notebook), `optimized-cnn+context` |
| `04_SourceTransformer.ipynb` | 3 | `source-transformer` (`SourceTransformer`: self-attention over the 20 source-group tokens) |
| `05_FacilityTransformer.ipynb` | 4 | `facility-transformer` (`FacilityTransformer`: self-attention over the 32 nearest facilities) |
| `06_OptimizedSourceTransformer.ipynb` | 5 | `optimized-source-transformer` (`OptimizedSourceTransformer`: source tokens with a year encoding plus the other context inputs and token dropout, refit on all training stations) |

The `+context` runs (`01`, `02`, `03`) repeat a model with the context as extra inputs, so the effect of the context
can be compared across model families. Since benchmark v5 every model with context gets `year`, `month`,
`n_substances` and `dataset_name` (published by 26H.DENG). `pfas_sum` sums whatever the lab analysed, so the analysed
panel (monitoring programme, compound count) and the season explain much of the measured level; `year` stays because
detection limits drift.

The models, preprocessing and the shared training loop live in `src/pfas_trace/model/`. The training loop
(`fit_and_log`) logs per epoch the train/validation losses, validation RMSE/MAE/R² overall and per sample matrix,
learning rate, gradient norm and timings, plus system metrics, diagnostic plots, the epoch history
(`history/epochs.csv`), the test predictions (`evaluation/test_predictions.parquet`), the preprocessing objects
and the model. The device is picked automatically (CUDA, Apple MPS, CPU).

### Running on the JupyterHub (note.darker.dev)

The notebooks run unchanged on the JupyterHub; all configuration comes from environment variables, so no secret
is stored in the code. Set them in the hub environment:

```bash
MLFLOW_TRACKING_URI=http://mlflow:5000            # MLflow container on the docker network
FEATURE_STORAGE=bigquery                          # data/features.parquet is not in git
GOOGLE_APPLICATION_CREDENTIALS=/path/to/key.json  # service account with read access to pfas_import
```

`GOOGLE_APPLICATION_CREDENTIALS` must be a real environment variable (not a `.env` entry), because the Google
client library reads it directly.

The first cell of every training notebook makes `pfas_trace` importable: it is used as installed if possible,
otherwise from the repository the notebook lives in, otherwise the repository is cloned into `PFAS_TRACE_HOME`
(default `~/pfas-trace`, branch `PFAS_TRACE_REF`, default `main`) and installed with `pip install -e`. The kernel
needs Python 3.14. An existing clone is not updated automatically: run `git -C ~/pfas-trace pull` to get new code.

If MLflow rejects the requests with `403` / `Invalid Host header`, add `mlflow:5000` to `MLFLOW_SERVER_ALLOWED_HOSTS`
of the MLflow server.

## UI

The UI in `web/` opens with a scrolled map story of PFAS measurements in France. It continues into a free map with a
site inspector and a what-if predictor.

### Local development

You need `uv`, `pnpm`, Docker, the pmtiles CLI (`brew install pmtiles`) and MLflow access in `.env`
(`MLFLOW_TRACKING_URI=https://ml.darker.dev` with your credentials). You also need a 26H.DENG checkout of branch
`feature/pfas-ui` with its `.env` and `.env.docker`, because only that branch writes `pfas_facilities` until it is
merged. Here it is the worktree `../../ai/26H.DENG-pfas-ui`.

One command does the full setup and then serves the API on http://localhost:8000 and the UI on
http://localhost:5173 (story) and http://localhost:5173/#map (free map). Ctrl-C stops both. It skips `make tiles`
when `appdata/tiles/france.pmtiles` exists and uses `FEATURE_STORAGE=parquet` unless you exported another value:

```bash
make setup DENG_DIR=../../ai/26H.DENG-pfas-ui
```

Later, `make dev` starts only the API and the UI. The steps one by one, terminal 1:

```bash
export FEATURE_STORAGE=parquet  # local tables in data/; with bigquery, make predict overwrites the shared pfas_predictions
make features DENG_DIR=../../ai/26H.DENG-pfas-ui  # starts DENG's PostgreSQL, writes data/features, facility_tokens, facilities.parquet
make geo                        # map geometry, glyphs and basemap sprite
make tiles                      # France basemap into appdata/tiles (2.4 GB)
make predict                    # scores every site with pfas-trace@champion into data/predictions.parquet
make api                        # API on http://localhost:8000, keep it running
```

Terminal 2:

```bash
make web-install                # pnpm install in web/
make web-dev                    # http://localhost:5173 (story), http://localhost:5173/#map (free map)
```

The API answers `/api/health` with `starting` while it builds its snapshot (a few seconds), then with `ok`.

`make predict` and `make api` use the MLflow model `pfas-trace` with alias `champion`. To promote another run, use
`make champion RUN=<run_id>`. It runs `pfas-trace serving-check` first and registers and aliases the run only if
the check passes. Version 1 is the `optimized-cnn` run `6bf85c9e1460444ca4ede7f6e53c8a15`.

### Stack

`make app-up` builds and starts the app stack from `docker-compose.app.yml`, `make app-down` stops it. With
`OP_SERVICE_ACCOUNT_TOKEN` set, `app-up` reads the GCP credentials from 1Password and uses the `edge` profile,
otherwise the `local` profile. `make predict` runs `pfas-trace predict` with the variables from `.env`.

### Checks

`make ui-check` runs svelte-check, vitest, the production build, the bundle size check and the Playwright budgets.
You need `pnpm install` in `web/`, the Playwright Chromium (`pnpm -C web exec playwright install chromium`) and `uv`.
Playwright starts the fixture API (`tests/fixtures/serve_fixture.py`, port 8765) and `vite preview` (port 4173)
itself, so nothing has to run beforehand. The fps budget needs a real GPU.

The prod runbook is in [docs/designs/pfas-ui.md](docs/designs/pfas-ui.md), section 14.

# License
proprietary (for now)