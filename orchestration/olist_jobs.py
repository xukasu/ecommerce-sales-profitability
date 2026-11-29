"""Run the existing Olist loader and dbt with isolated evidence for each workflow run."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.parse import quote, urlencode


ROOT = Path(__file__).resolve().parents[1]
BASELINE_TEST = 'test.olist_analytics.focused_olist_baseline'


class JobError(ValueError):
    """Configuration or prerequisite evidence is invalid."""


def required_environment(name: str) -> str:
    value = os.environ.get(name, '').strip()
    if not value:
        raise JobError(f'Set {name} before starting the workflow.')
    return value


def executable(name: str) -> str:
    configured = required_environment(name)
    resolved = shutil.which(configured)
    if resolved is None:
        raise JobError(f'{name} must point to an installed executable.')
    return resolved


def database_target() -> dict[str, str]:
    target = {
        'host': os.environ.get('OLIST_DBT_HOST', '127.0.0.1').strip(),
        'port': os.environ.get('OLIST_DBT_PORT', '5432').strip(),
        'dbname': os.environ.get('OLIST_DBT_DATABASE', 'olist_analytics').strip(),
    }
    if not all(target.values()) or not target['port'].isascii() or not target['port'].isdecimal():
        raise JobError('Specify one PostgreSQL host, database, and a numeric port.')
    if ',' in target['host'] or not 1 <= int(target['port']) <= 65535:
        raise JobError('Specify one PostgreSQL host and a port between 1 and 65535.')
    return target


def artifact_directory(run_id: str) -> Path:
    root = Path(os.environ.get('OLIST_RUN_DIR') or ROOT / 'data' / 'processed' / 'orchestration')
    return root.resolve() / f'run-{sha256(run_id.encode("utf-8")).hexdigest()[:24]}'


def read_json(path: Path) -> dict:
    try:
        result = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError) as error:
        raise JobError(f'Expected valid verification evidence at {path}.') from error
    if not isinstance(result, dict):
        raise JobError(f'Expected a JSON object at {path}.')
    return result


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as stage:
        temporary = Path(stage) / path.name
        temporary.write_text(json.dumps(payload, indent=2) + '\n', encoding='utf-8')
        temporary.replace(path)


def load(run_id: str, folder: Path, target: dict[str, str]) -> None:
    receipt = folder / 'load_complete.json'
    receipt.unlink(missing_ok=True)
    (folder / 'build_complete.json').unlink(missing_ok=True)
    env = os.environ.copy()
    credentials = {**target, 'user': required_environment('OLIST_WAREHOUSE_USER')}
    env['OLIST_WAREHOUSE_DSN'] = 'postgresql:///?' + urlencode(credentials, quote_via=quote)
    source = Path(os.environ.get('OLIST_SOURCE_DIR') or ROOT / 'data' / 'raw').resolve()
    reports = folder / 'warehouse'
    subprocess.run(
        [executable('OLIST_ANALYSIS_PYTHON'), '-B', str(ROOT / 'analysis' / 'warehouse_loader.py'),
         '--source-dir', str(source), '--report-dir', str(reports)],
        cwd=ROOT, env=env, check=True,
    )
    summary = read_json(reports / 'load_summary.json')
    if (summary.get('status') not in {'loaded', 'already_loaded'}
            or summary.get('focused_reconciliation') != {'passed': 11, 'total': 11}
            or not summary.get('source_version') or not isinstance(summary.get('batch_id'), int)):
        raise JobError('Warehouse output does not contain the reconciled Olist snapshot.')
    write_json(receipt, {
        'run_id': run_id, 'database': target, 'source_version': summary['source_version'],
        'batch_id': summary['batch_id'], 'status': summary['status'],
    })
    print(f'Warehouse reconciliation verified. Run evidence: {folder}', flush=True)


def build(run_id: str, folder: Path, target: dict[str, str]) -> None:
    receipt = folder / 'build_complete.json'
    receipt.unlink(missing_ok=True)
    evidence = read_json(folder / 'load_complete.json')
    if (evidence.get('run_id') != run_id or evidence.get('database') != target
            or evidence.get('status') not in {'loaded', 'already_loaded'}
            or not isinstance(evidence.get('batch_id'), int)
            or not evidence.get('source_version')):
        raise JobError('dbt requires a successful load for this run and PostgreSQL database.')
    schema = os.environ.get('OLIST_DBT_SCHEMA', 'analytics').strip()
    if not schema or schema.lower() in {'warehouse', 'reporting'}:
        raise JobError('Set OLIST_DBT_SCHEMA to a dedicated analytics schema.')
    env = os.environ.copy()
    env.update(OLIST_DBT_HOST=target['host'], OLIST_DBT_PORT=target['port'],
               OLIST_DBT_DATABASE=target['dbname'], OLIST_DBT_SCHEMA=schema)
    required_environment('OLIST_DBT_USER')
    env.setdefault('DO_NOT_TRACK', '1')
    project = ROOT / 'dbt'
    target_path = folder / 'dbt' / 'target'
    results_path = target_path / 'run_results.json'
    results_path.unlink(missing_ok=True)
    subprocess.run(
        [executable('OLIST_DBT_EXECUTABLE'), 'build', '--project-dir', str(project),
         '--profiles-dir', str(project), '--target-path', str(target_path),
         '--log-path', str(folder / 'dbt' / 'logs')],
        cwd=ROOT, env=env, check=True,
    )
    results = read_json(results_path).get('results')
    if not isinstance(results, list) or any(not isinstance(row, dict) or not isinstance(row.get('unique_id'), str) for row in results):
        raise JobError('dbt output is missing its structured run results.')
    models = [row for row in results if row['unique_id'].startswith('model.')]
    tests = [row for row in results if row['unique_id'].startswith('test.')]
    if (not models or not any(row['unique_id'] == BASELINE_TEST for row in tests)
            or any(row['status'] != 'success' for row in models)
            or any(row['status'] != 'pass' for row in tests)):
        raise JobError('dbt output must show a successful model build and all tests passing, including the focused Olist baseline.')
    write_json(receipt, {
        'run_id': run_id, 'source_version': evidence['source_version'],
        'batch_id': evidence['batch_id'], 'schema': schema,
        'models_built': len(models), 'data_tests_passed': len(tests),
    })
    print(f'Analytics ready. {len(models)} models and {len(tests)} passing data tests. Run evidence: {folder}', flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('load', 'build'))
    parser.add_argument('--run-id', required=True, help='Airflow Dag run identity shared between tasks')
    args = parser.parse_args()
    try:
        if not args.run_id.strip():
            raise JobError('The workflow run ID must contain text.')
        action = load if args.action == 'load' else build
        action(args.run_id, artifact_directory(args.run_id), database_target())
    except JobError as error:
        print(f'Olist {args.action}: {error}', file=sys.stderr)
        return 2
    except subprocess.CalledProcessError as error:
        print(f'Olist {args.action}: subprocess exited with status {error.returncode}.', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
