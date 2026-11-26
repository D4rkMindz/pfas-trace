# One image for `api` (uvicorn) and `predictor` (pfas-trace predict --watch); compose sets the command.
#
# pyproject.toml points pfas-import at the sibling checkout ../../ai/26H.DENG-pfas-ui, outside the build
# context. Pass it as a named context and it is copied to /ai/26H.DENG-pfas-ui, where uv expects it from
# WORKDIR /srv/pfas:
#   docker build --build-context deng=../../ai/26H.DENG-pfas-ui -f docker/api/Dockerfile .
# TODO before deploy: pfas-import becomes a pinned git source (plan P1); then drop the deng context.
FROM scratch AS deng

FROM ghcr.io/astral-sh/uv:python3.14-bookworm-slim
ENV UV_COMPILE_BYTECODE=1 UV_NO_CACHE=1 UV_LINK_MODE=copy UV_PROJECT_ENVIRONMENT=/opt/venv PATH=/opt/venv/bin:$PATH
COPY --from=deng /pyproject.toml /README.md /ai/26H.DENG-pfas-ui/
COPY --from=deng /src /ai/26H.DENG-pfas-ui/src
WORKDIR /srv/pfas
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
# The lock pins CUDA torch; skip it and its nvidia/triton wheels, then install the CPU build.
RUN skip=$(sed -n 's/^name = "\(torch\|triton\|nvidia-[^"]*\)"$/--no-install-package \1/p' uv.lock | tr '\n' ' ') \
 && uv sync --frozen --no-dev $skip \
 && uv pip install --python /opt/venv/bin/python --index-url https://download.pytorch.org/whl/cpu torch
RUN useradd --system --uid 10001 pfas
USER pfas
EXPOSE 8000
CMD ["uvicorn", "pfas_trace.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
