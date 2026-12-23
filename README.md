# Citi Bike agentic data and MLOps pipeline

A local MLOps pipeline that streams Citi Bike GBFS 2.3 station data through Kafka, validates it
with an Airflow-scheduled LangGraph agent into Delta Lake on SeaweedFS, and trains, serves, and
monitors a model that predicts available bikes 15 minutes ahead.

The agent (OpenAI) only picks two bounded policies per batch: whether to accept a known
bike-count alias, and whether to allow a 15-minute freshness grace. It is called only when the
batch contains observations that either policy could recover. Deterministic code applies
them; the model never runs generated code or changes the station validation rules. Each batch
report scores the plan against the deterministic reference policy and records model latency and
token usage.

```mermaid
flowchart LR
    GBFS[Citi Bike GBFS] --> Producer[Live producer]
    Producer --> Kafka[Kafka]
    Kafka --> Sensor[Airflow backlog sensor]
    Sensor --> Graph[LangGraph task]
    OpenAI --> Graph
    Graph -->|repair infeasible choice up to twice| Graph
    Graph --> Delta[(Delta Lake on SeaweedFS)]
    Graph --> Audit[Reports and quarantine]
    Graph -->|latest station features| Redis
    History[Raw synthetic or collected history] --> dbt[dbt feature models and tests]
    Delta --> dbt
    dbt --> Feast[Feast offline features]
    Feast --> Training[Airflow training DAG]
    Training --> Registry[MLflow registry]
    Feast --> Redis[(Redis online features)]
    Registry --> Artifacts[(SeaweedFS artifacts)]
    Client[Client application] --> API[FastAPI serving]
    API --> Redis
    API --> Registry
    API --> Client
    API -->|bike.prediction_audit.v1| AuditKafka[Kafka audit topic]
    AuditKafka --> AuditSink[Airflow audit sink]
    AuditSink --> AuditDelta[(Prediction audits in Delta)]
    AuditDelta --> Monitor[Airflow monitoring DAG]
    Delta --> Monitor
    Feast -->|training reference| Monitor
    Registry -->|champion metrics| Monitor
    Monitor --> Monitoring[MLflow monitoring experiment]
```

## Quick start

Python 3.11+, `uv`, and Docker Desktop are required. Install the project and create the local
environment file:

```powershell
uv sync --locked --extra dbt
Copy-Item .env.example .env
```

Add `OPENAI_API_KEY` to `.env`, then run the complete local pipeline:

```powershell
uv run python main.py
```

For a deterministic run without an OpenAI call:

```powershell
uv run python main.py --fixture
```

Use `uv run python main.py --help` for launcher options. All application settings and defaults
are listed in `.env.example`.

Training promotes a model to `champion` only if it beats the persistence baseline. Hourly
monitoring results land in the `bike-availability-monitoring` MLflow experiment; monitoring is
advisory and never moves the `champion` alias.

Citi Bike discovery feed: https://gbfs.citibikenyc.com/gbfs/2.3/gbfs.json  
GBFS reference: https://gbfs.org/documentation/reference/  
OpenAI structured outputs: https://developers.openai.com/api/docs/guides/structured-outputs
