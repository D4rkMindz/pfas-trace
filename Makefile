# uv warns on every call when a shell has another project's (or a relative) VIRTUAL_ENV activated
unexport VIRTUAL_ENV

JUPYTER_PORT := 8888
# password for local: XEfyLLhBxrK6LGGUMnDboT2*MFKbbfJe8_QqkgiQaNouuUtxPDt@m46j7@uFQHnG8-GP@ohsvZNp26qHrKxGh3MA6jbdgka9o
# for hashing your own: run
#  $ uv run python -c "from jupyter_server.auth import passwd; print(passwd('<your password>'))"
#  > argon2:$argon2id$v=19$m=10240,t=10,p=8$yqO/ISF45iJk38QaWUVOuQ$ZIxTrQ0Ct/RWe7TyEybtE9hAa4wsEnNdkbMmyEer16s
# copy the hash and replace $ with $$
# e.g. JUPYTER_HASH := argon2:$$argon2id$$v=19$$m=10240,t=10,p=8$$jzgEK6rOSQAsIhmXxjquiw$$9r/lNO2A4sEg100hY8i9eRYkwsmBMDmYreVAQunIG9I
JUPYTER_HASH := argon2:$$argon2id$$v=19$$m=10240,t=10,p=8$$rY8cl6Wazdeg+pNQLv30QQ$$DO+De0k+Ej91yi0io3yAvHDtRVuEiF2SZhbMlMpqCT8

.phony: lab
lab:
	uv run --env-file .env jupyter lab --ServerApp.port=$(JUPYTER_PORT) --ServerApp.port_retries=0 --PasswordIdentityProvider.hashed_password='$(JUPYTER_HASH)'

# No --env-file: tests/conftest.py isolates MLflow and DATA_DIR from .env.
.phony: test
test:
	uv run --group dev pytest -q

########################################################################################################################
# Features (extracted by the 26H.DENG pipeline, package pfas_import)
########################################################################################################################
# DENG runs with the local object store (one folder per bucket under its LOCAL_DATA_DIR) and TARGET=local, so its
# ingestion state lives in the PostgreSQL of DENG's docker stack; `features` starts that one container.
DENG_DIR ?= ../../ai/26H.DENG
# env -u VIRTUAL_ENV: an activated venv of this project would make uv warn on every DENG call
DENG := cd $(DENG_DIR) && env -u VIRTUAL_ENV OBJECT_STORE=local TARGET=local uv run --env-file .env
# Fixed project name: every DENG checkout (worktrees too) shares the one pi-postgres container and its volume.
DENG_COMPOSE := cd $(DENG_DIR) && docker compose -p 26hdeng --env-file .env --env-file .env.docker
DENG_IMPORT_DIR = $(shell $(DENG) python -c "from pfas_import.config import get_settings; s = get_settings(); print(s.local_data_dir / s.buckets[1])")

.phony: features
features:
	$(DENG_COMPOSE) up -d --wait postgres
	$(DENG) pfas_import extract
	$(DENG) pfas_import transform
	cp "$(DENG_IMPORT_DIR)/last_import.parquet" data/features.parquet
	cp "$(DENG_IMPORT_DIR)/last_facility_tokens.parquet" data/facility_tokens.parquet
	cp "$(DENG_IMPORT_DIR)/last_facilities.parquet" data/facilities.parquet
	cp "$(DENG_IMPORT_DIR)/last_substances.parquet" data/substances.parquet

########################################################################################################################
# Docker
########################################################################################################################
COMPOSE := docker compose --env-file .env --env-file .env.docker

.phony: up down stop
up:
	@$(COMPOSE) up -d

down:
	@$(COMPOSE) down

stop:
	@$(COMPOSE) down -v --rmi all --remove-orphans
########################################################################################################################
# UI geo assets (départements, communes, glyphs)
########################################################################################################################
.phony: geo glyphs
geo:
	uv run python scripts/geo.py
glyphs: geo

.phony: api web-install web-dev
api:
	uv run --env-file .env pfas-trace api

web-install:
	pnpm -C web install

web-dev:
	pnpm -C web dev

# One command from a fresh checkout to the running UI; Ctrl-C stops the API and the web server.
# FEATURE_STORAGE defaults to parquet so predict never overwrites the shared BigQuery pfas_predictions.
.phony: setup dev
setup: export FEATURE_STORAGE ?= parquet
setup:
	$(MAKE) features geo web-install
	@[ -f $(APPDATA)/tiles/france.pmtiles ] || $(MAKE) tiles
	$(MAKE) predict
	$(MAKE) dev

# parquet too: DENG publishes no pfas_facilities to BigQuery, so the API cannot build its snapshot from there.
dev: export FEATURE_STORAGE ?= parquet
dev:
	$(MAKE) -j2 api web-dev

########################################################################################################################
# App stack (docker-compose.app.yml), tiles, predict
########################################################################################################################
APPDATA ?= ./appdata
# .env.local: the env srv67 writes from services.yml.
APP_COMPOSE := APPDATA=$(APPDATA) docker compose $(if $(wildcard .env.local),--env-file .env.local) -f docker-compose.app.yml --profile $(if $(OP_SERVICE_ACCOUNT_TOKEN),edge,local)

.phony: app-up app-down predict tiles
app-up:
	@mkdir -p $(APPDATA)/tiles
ifneq ($(OP_SERVICE_ACCOUNT_TOKEN),)
	op read --force --out-file $(APPDATA)/gcp-reader.json "op://srv67/pfas-gcp-reader/credential"
	op read --force --out-file $(APPDATA)/gcp-predictor.json "op://srv67/pfas-gcp-predictor/credential"
	chmod 644 $(APPDATA)/gcp-*.json
endif
	@rm -f $(APPDATA)/api.env $(APPDATA)/predictor.env
	@[ ! -f $(APPDATA)/gcp-reader.json ] || echo GOOGLE_APPLICATION_CREDENTIALS=/appdata/gcp-reader.json > $(APPDATA)/api.env
	@[ ! -f $(APPDATA)/gcp-predictor.json ] || echo GOOGLE_APPLICATION_CREDENTIALS=/appdata/gcp-predictor.json > $(APPDATA)/predictor.env
	$(if $(OP_SERVICE_ACCOUNT_TOKEN),VITE_GA_ID=$$(op read "op://srv67/pfas-g-tag-id/credential")) $(APP_COMPOSE) up -d --build

app-down:
	$(APP_COMPOSE) down

predict:
	uv run --env-file .env pfas-trace predict

# Promote an MLflow run to pfas-trace@champion, only if it serves the predictions it logged (make champion RUN=<run_id>).
.phony: champion
champion:
	@[ -n "$(RUN)" ] || { echo "usage: make champion RUN=<run_id>"; exit 1; }
	uv run --env-file .env pfas-trace promote $(RUN)

# Protomaps daily build (https://maps.protomaps.com/builds/), France bbox.
PMTILES_SRC ?= $(shell date -u -v-2d +%Y%m%d 2>/dev/null || date -u -d '2 days ago' +%Y%m%d)
tiles:
	@command -v pmtiles >/dev/null || { echo "pmtiles CLI missing: brew install pmtiles, or https://github.com/protomaps/go-pmtiles/releases"; exit 1; }
	@mkdir -p $(APPDATA)/tiles
	pmtiles extract https://build.protomaps.com/$(PMTILES_SRC).pmtiles $(APPDATA)/tiles/france.pmtiles --bbox=-5.5,41.2,9.8,51.2 --maxzoom=13

.phony: ui-check
ui-check:
	pnpm -C web check
	pnpm -C web test --run
	pnpm -C web build
	pnpm -C web size
	pnpm -C web exec playwright test

# Every graphic of the final presentation into docs/presentation/figures: the plots (read from MLflow, nothing is
# logged or rerun) and the draw.io diagrams of docs/presentation as PNG.
DRAWIO ?= /Applications/draw.io.app/Contents/MacOS/draw.io
.phony: presentation
presentation:
	@[ -x "$(DRAWIO)" ] || { echo "draw.io missing: brew install --cask drawio, or set DRAWIO=<path to the draw.io binary>"; exit 1; }
	uv run --env-file .env python docs/presentation/figures.py --features data/features.parquet
	for f in docs/presentation/*.drawio; do "$(DRAWIO)" --export --format png --scale 2 --border 20 --output "docs/presentation/figures/$$(basename "$$f" .drawio).png" "$$f"; done
