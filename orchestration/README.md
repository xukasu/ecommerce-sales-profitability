# Olist workflow orchestration

The `olist_warehouse` Airflow Dag validates the eight source CSVs, loads or rechecks the warehouse snapshot, and builds the verified analytics models. This workflow uses the existing loader and dbt definitions. A successful build leaves evidence for a downstream consumer such as the analytics assistant.

| Task | Required outcome |
| --- | --- |
| `load_and_reconcile` | The loader commits a first load or rechecks the same source fingerprint. All 11 warehouse checks must pass before the task records a success marker. |
| `build_analytics` | The task verifies the successful loader marker and matching PostgreSQL endpoint, then runs `dbt build`. The build must include the focused Olist baseline test. |

The second task uses Airflow’s default all-success dependency. A failed child command can retry once. Configuration and evidence errors stop the task immediately. A failed warehouse reconciliation rolls back a new load and blocks dbt. Set a dedicated analytics schema for dbt. The loader and dbt use a shared host, port, and database with separately configured database users. [Warehouse load contract](../warehouse/README.md) · [dbt model guide](../dbt/README.md) · [Airflow Dag runs and trigger rules](https://airflow.apache.org/docs/apache-airflow/3.4.0/core-concepts/dag-run.html)

The historical extract defaults to manual runs. Set `OLIST_AIRFLOW_SCHEDULE` for a schedule, for example `@once` for a one-time scheduled demonstration. The Dag uses UTC, allows one active run, and skips historical catchup. An unchanged extract can be rechecked safely. Loading a different fingerprint still requires an empty migrated warehouse. [Airflow scheduling](https://airflow.apache.org/docs/apache-airflow/3.4.0/authoring-and-scheduling/cron.html)

## Set up the local runtime

Run these commands in a Linux shell with Python 3.13. Windows can use a Linux VM, WSL2, or a Linux container. The Airflow, Python analysis, and dbt environments are separate so each keeps its own dependency versions. [Airflow prerequisites](https://airflow.apache.org/docs/apache-airflow/stable/installation/prerequisites.html) · [Airflow installation with constraints](https://airflow.apache.org/docs/apache-airflow/3.4.0/installation/installing-from-pypi.html)

```bash
export OLIST_PROJECT_ROOT=/absolute/path/to/ecommerce-sales-profitability
export OLIST_ENV_ROOT="$HOME/.local/share/olist/envs"
python3.13 -m venv "$OLIST_ENV_ROOT/airflow"
python3.13 -m venv "$OLIST_ENV_ROOT/analysis"
python3.13 -m venv "$OLIST_ENV_ROOT/dbt"

"$OLIST_ENV_ROOT/airflow/bin/python" -m pip install \
  -r "$OLIST_PROJECT_ROOT/orchestration/requirements.txt" \
  --constraint https://raw.githubusercontent.com/apache/airflow/constraints-3.4.0/constraints-3.13.txt
"$OLIST_ENV_ROOT/analysis/bin/python" -m pip install -r "$OLIST_PROJECT_ROOT/requirements.txt"
"$OLIST_ENV_ROOT/dbt/bin/python" -m pip install -r "$OLIST_PROJECT_ROOT/dbt/requirements.txt"
```

Apply the warehouse and dbt setup documented above before the first run. Use a PostgreSQL endpoint reachable from the Linux task process. Set a private PostgreSQL password file for the configured accounts. The environment below shows the default host, database, schema, and port. Change the host and port to the endpoint visible from the Airflow runtime. [PostgreSQL password-file configuration](https://www.postgresql.org/docs/17/libpq-pgpass.html)

```bash
export AIRFLOW_HOME="$HOME/.local/share/olist/airflow"
export AIRFLOW__CORE__DAGS_FOLDER="$OLIST_PROJECT_ROOT/orchestration/dags"
export AIRFLOW__CORE__LOAD_EXAMPLES=False
export AIRFLOW__CORE__DAGS_ARE_PAUSED_AT_CREATION=True
export AIRFLOW__API__HOST=127.0.0.1
export OLIST_ANALYSIS_PYTHON="$OLIST_ENV_ROOT/analysis/bin/python"
export OLIST_DBT_EXECUTABLE="$OLIST_ENV_ROOT/dbt/bin/dbt"
export OLIST_DBT_HOST=127.0.0.1
export OLIST_DBT_PORT=5432
export OLIST_DBT_DATABASE=olist_analytics
export OLIST_WAREHOUSE_USER=your_warehouse_login
export OLIST_DBT_USER=your_dbt_login
export OLIST_DBT_ROLE=olist_dbt_transform
export OLIST_DBT_SCHEMA=analytics
export PGPASSFILE="$HOME/.pgpass"
chmod 600 "$PGPASSFILE"
```

The loader reads `data/raw` by default. Set `OLIST_SOURCE_DIR` to point to another local extract directory. Run artifacts default to `data/processed/orchestration` and are excluded from Git. Set `OLIST_RUN_DIR` to write them elsewhere. [Raw input and rebuild instructions](../warehouse/README.md)

## Run and inspect

Start the local Airflow services in a terminal. After the API server and scheduler are ready, use a second terminal with the same environment to unpause the Dag. The commands below use the default manual mode. If you configured `OLIST_AIRFLOW_SCHEDULE=@once` before starting Airflow, unpause the Dag and list its runs to inspect the one scheduled by Airflow. [Airflow quick start](https://airflow.apache.org/docs/apache-airflow/stable/start.html) · [Airflow CLI reference](https://airflow.apache.org/docs/apache-airflow/3.4.0/cli-and-env-variables-ref.html)

```bash
"$OLIST_ENV_ROOT/airflow/bin/airflow" standalone
```

```bash
"$OLIST_ENV_ROOT/airflow/bin/airflow" dags unpause olist_warehouse
"$OLIST_ENV_ROOT/airflow/bin/airflow" dags trigger olist_warehouse --run-id local-verification
"$OLIST_ENV_ROOT/airflow/bin/airflow" dags list-runs -d olist_warehouse
```

The task logs print the run’s evidence directory. `warehouse/load_summary.json` and `warehouse/focused_reconciliation.csv` show the warehouse result. `dbt/target/run_results.json` records the models and tests. `build_complete.json` is written only after both stages succeed and identifies the verified source and warehouse batch. A same-source rerun records `already_loaded` and rechecks the models.

To reproduce a reconciliation failure, use a temporary project copy and a separate empty migrated database. In the copied SQL, change the expected `eligible_items` count from `112279` to `112280` and run the Dag against the disposable database with the same source files. The load should fail, dbt should have the `upstream_failed` state, and the nine warehouse tables should remain empty. [Focused warehouse check](../warehouse/checks/focused_olist_reconciliation.sql)

Run the orchestration job unit tests without an Airflow service from the repository root.

```bash
python -m unittest discover -s orchestration -p 'test_olist_jobs.py' -v
```

## Local verification

| Check | Observed result |
| --- | --- |
| Airflow 3.4 scheduled run and manual rerun | Both runs reused batch 2, passed all 11 warehouse checks, built 10 dbt models, and passed 74 dbt data tests. Each run published a readiness receipt for the same source fingerprint. PostgreSQL retained exactly one batch. |
| Workflow job unit tests | Five passed. |
| Reconciliation rollback | An isolated Airflow run failed after one retry on the altered `eligible_items` checkpoint. dbt was marked `upstream_failed` without starting. All nine warehouse tables remained empty and no readiness receipt was published. |
