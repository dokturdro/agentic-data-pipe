FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.12.6 /uv /usr/local/bin/uv

WORKDIR /app
ENV PATH=/app/.venv/bin:$PATH
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --no-cache --no-install-project
COPY src ./src
COPY feature_repo ./feature_repo
RUN uv sync --locked --no-dev --no-cache --no-editable

CMD ["uvicorn", "agenticdatapipe.api:app", "--host", "0.0.0.0", "--port", "8000"]
