FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.13.10 /uv /bin/uv

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* && install -d -o 50000 /opt/registry

WORKDIR /opt/grade
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    UV_CONCURRENT_DOWNLOADS=2 uv sync --frozen --no-dev --extra bert --extra lgbm
COPY 01_src/*.py ./

RUN useradd --create-home --no-log-init --uid 50000 --gid 0 grade
ENV PATH="/opt/grade/.venv/bin:$PATH" PYTHONPATH=/opt/grade \
    HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 MLFLOW_DISABLE_TELEMETRY=true GIT_PYTHON_REFRESH=quiet \
    MLFLOW_TRACKING_URI=sqlite:////opt/registry/mlflow.db
USER grade
WORKDIR /opt/registry
EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
