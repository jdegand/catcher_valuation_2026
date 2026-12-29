import argparse
import gc
from pathlib import Path
import subprocess
import sys
from typing import Optional
from prefect import flow, task

PROJECT_ROOT = Path(__file__).resolve().parent
DBT_BIN = Path(sys.executable).parent / "dbt"

INGEST_SCRIPT = "scripts/01_ingest_savant.py"

MODEL_SCRIPTS = [
    "scripts/02_framing_abs_model.py",
    "scripts/03_bullpen_steals.py",
    "scripts/04_stance_durability.py",
    "scripts/05_variance_report.py",
]


@task(
    name="ingest-baseball-savant",
    retries=3,
    retry_delay_seconds=30,
    log_prints=True,
)
def run_ingestion(script_rel_path: str = INGEST_SCRIPT) -> None:
    subprocess.run(
        [sys.executable, str(PROJECT_ROOT / script_rel_path)],
        cwd=PROJECT_ROOT,
        check=True,
    )
    gc.collect()


@task(name="dbt-build-36-tests", log_prints=True)
def run_dbt_build() -> None:
    # Runs all staging/intermediate/mart models + 36 schema/integrity tests
    dbt_cmd = str(DBT_BIN) if DBT_BIN.exists() else "dbt"
    subprocess.run(
        [dbt_cmd, "build"],
        cwd=PROJECT_ROOT,
        check=True,
    )
    gc.collect()


@task(name="run-modeling-script", log_prints=True)
def run_script(script_rel_path: str) -> None:
    # Subprocess isolation ensures DuckDB read_only handles and float32 arrays are freed on exit
    subprocess.run(
        [sys.executable, str(PROJECT_ROOT / script_rel_path)],
        cwd=PROJECT_ROOT,
        check=True,
    )
    gc.collect()


@flow(name="catcher-valuation-2026", log_prints=True)
def catcher_valuation_flow(
    skip_ingest: bool = False,
    skip_dbt: bool = False,
    only_script: Optional[str] = None,
) -> None:
    if only_script:
        target = only_script if only_script.startswith("scripts/") else f"scripts/{only_script}"
        run_script.with_options(name=f"run-{Path(target).stem}")(target)
        return

    if not skip_ingest:
        run_ingestion()

    if not skip_dbt:
        run_dbt_build()

    for script in MODEL_SCRIPTS:
        run_script.with_options(name=f"run-{Path(script).stem}")(script)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Orchestrate Catcher Valuation 2026 pipeline")
    parser.add_argument(
        "--skip-ingest",
        action="store_true",
        help="Skip Savant CSV download and DuckDB raw load (use existing catcher_eval.duckdb)",
    )
    parser.add_argument(
        "--skip-dbt",
        action="store_true",
        help="Skip dbt build if warehouse marts are already up to date",
    )
    parser.add_argument(
        "--only-script",
        type=str,
        default=None,
        help="Run a single modeling script (e.g. 05_variance_report.py)",
    )
    args = parser.parse_args()

    catcher_valuation_flow(
        skip_ingest=args.skip_ingest,
        skip_dbt=args.skip_dbt,
        only_script=args.only_script,
    )
