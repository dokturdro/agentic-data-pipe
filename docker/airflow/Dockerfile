FROM apache/airflow:slim-3.3.1-python3.12

COPY --from=ghcr.io/astral-sh/uv:0.12.6 /uv /usr/local/bin/uv

WORKDIR /opt/airflow/project
COPY --chown=airflow:root pyproject.toml uv.lock README.md ./

# keep the base image Airflow version and take everything else from uv.lock,
# except FastAPI, which Airflow caps below the locked version
RUN uv export --quiet --locked --no-dev --extra dbt --no-emit-project --no-emit-package fastapi \
        --no-hashes --output-file /tmp/requirements.txt \
    && uv pip install --no-cache \
        "apache-airflow[postgres]==${AIRFLOW_VERSION}" \
        apache-airflow-providers-standard \
        --requirement /tmp/requirements.txt

# preinstall so dbt runs offline
RUN python -c "import duckdb; c=duckdb.connect(); c.execute('INSTALL delta'); c.execute('INSTALL httpfs')"

COPY --chown=airflow:root src ./src
COPY --chown=airflow:root dbt ./dbt
RUN uv pip install --no-cache --no-deps .
