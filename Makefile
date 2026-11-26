JUPYTER_PORT := 8888
# password for local: XEfyLLhBxrK6LGGUMnDboT2*MFKbbfJe8_QqkgiQaNouuUtxPDt@m46j7@uFQHnG8-GP@ohsvZNp26qHrKxGh3MA6jbdgka9o
# for hashing your own: run
#  $ uv run python -c "from jupyter_server.auth import passwd; print(passwd('<your password>'))"
#  > argon2:$argon2id$v=19$m=10240,t=10,p=8$yqO/ISF45iJk38QaWUVOuQ$ZIxTrQ0Ct/RWe7TyEybtE9hAa4wsEnNdkbMmyEer16s
# copy the hash and replace $ with $$
# e.g. JUPYTER_HASH := argon2:$$argon2id$$v=19$$m=10240,t=10,p=8$$jzgEK6rOSQAsIhmXxjquiw$$9r/lNO2A4sEg100hY8i9eRYkwsmBMDmYreVAQunIG9I
JUPYTER_HASH := argon2:$$argon2id$$v=19$$m=10240,t=10,p=8$$yqO/ISF45iJk38QaWUVOuQ$$ZIxTrQ0Ct/RWe7TyEybtE9hAa4wsEnNdkbMmyEer16s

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
# ingestion state lives in the PostgreSQL of DENG's docker stack, which must be running (`make up` in DENG_DIR).
DENG_DIR ?= ../../ai/26H.DENG
DENG := cd $(DENG_DIR) && OBJECT_STORE=local TARGET=local uv run --env-file .env
DENG_IMPORT_DIR = $(shell $(DENG) python -c "from pfas_import.config import get_settings; s = get_settings(); print(s.local_data_dir / s.buckets[1])")

.phony: features
features:
	$(DENG) pfas_import extract
	$(DENG) pfas_import transform
	cp "$(DENG_IMPORT_DIR)/last_import.parquet" data/features.parquet
	cp "$(DENG_IMPORT_DIR)/last_facility_tokens.parquet" data/facility_tokens.parquet
	cp "$(DENG_IMPORT_DIR)/last_facilities.parquet" data/facilities.parquet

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

.phony: web-dev
web-dev:
	pnpm -C web dev

########################################################################################################################
# App stack (docker-compose.app.yml), tiles, predict
########################################################################################################################
APPDATA ?= ./appdata
APP_COMPOSE := APPDATA=$(APPDATA) docker compose -f docker-compose.app.yml --profile $(if $(OP_SERVICE_ACCOUNT_TOKEN),edge,local)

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
	$(APP_COMPOSE) up -d --build

app-down:
	$(APP_COMPOSE) down

predict:
	uv run --env-file .env pfas-trace predict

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
