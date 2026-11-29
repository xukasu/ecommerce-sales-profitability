"""Orchestrate validation, warehouse reconciliation, and dbt for the Olist extract."""

from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
import subprocess
import sys

from airflow.sdk import dag, get_current_context, task
from airflow.sdk.exceptions import AirflowFailException


def _run_job(action: str) -> None:
    project_root = Path(
        os.environ.get("OLIST_PROJECT_ROOT") or Path(__file__).resolve().parents[2]
    ).resolve()
    run_id = get_current_context()["ti"].run_id
    command = [
        sys.executable,
        str(project_root / "orchestration" / "olist_jobs.py"),
        action,
        "--run-id",
        run_id,
    ]

    try:
        subprocess.run(command, cwd=project_root, check=True)
    except subprocess.CalledProcessError as error:
        if error.returncode == 2:
            raise AirflowFailException(
                f"Olist {action} failed validation or configuration checks."
            ) from error
        raise


@dag(
    dag_id="olist_warehouse",
    description="Validate and reconcile the Olist snapshot before building analytics.",
    start_date=datetime(2025, 1, 1, tzinfo=timezone.utc),
    schedule=os.environ.get("OLIST_AIRFLOW_SCHEDULE", "").strip() or None,
    catchup=False,
    max_active_runs=1,
    default_args={"retries": 1, "retry_delay": timedelta(minutes=1)},
    tags=["olist", "warehouse", "dbt"],
)
def olist_warehouse():
    @task(do_xcom_push=False)
    def load_and_reconcile():
        """Validate the source and load or recheck the warehouse snapshot."""
        _run_job("load")

    @task(do_xcom_push=False)
    def build_analytics():
        """Build and test the reporting models after reconciliation succeeds."""
        _run_job("build")

    load_and_reconcile() >> build_analytics()


olist_warehouse_dag = olist_warehouse()
