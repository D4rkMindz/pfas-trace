# One image for `api` (uvicorn) and `predictor` (pfas-trace predict --watch); compose sets the command.
# pfas-import comes from its GitHub archive at the commit pyproject.toml pins.
FROM ghcr.io/astral-sh/uv:python3.14-bookworm-slim
ENV UV_COMPILE_BYTECODE=1 UV_NO_CACHE=1 UV_LINK_MODE=copy UV_PROJECT_ENVIRONMENT=/opt/venv PATH=/opt/venv/bin:$PATH
WORKDIR /srv/pfas
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
# The lock pins CUDA torch; skip it and its nvidia/triton wheels, then install the CPU build.
RUN skip=$(sed -n 's/^name = "\(torch\|triton\|nvidia-[^"]*\)"$/--no-install-package \1/p' uv.lock | tr '\n' ' ') \
 && uv sync --frozen --no-dev $skip \
 && uv pip install --python /opt/venv/bin/python --index-url https://download.pytorch.org/whl/cpu torch
# GEO_DIR: the api builds the départements and the story figures from these.
COPY web/public/geo ./web/public/geo
# data/: the BigQuery cache (DATA_DIR/bigquery); the app dir is root-owned.
RUN useradd --system --uid 10001 pfas && install -d -o pfas /srv/pfas/data
USER pfas
EXPOSE 8000
CMD ["uvicorn", "pfas_trace.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
