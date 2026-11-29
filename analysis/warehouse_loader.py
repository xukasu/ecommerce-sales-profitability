"""Load one validated Olist source snapshot and verify warehouse metrics before commit."""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from decimal import Decimal
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import psycopg
from psycopg import sql
from psycopg.pq import TransactionStatus

from warehouse_source import WarehouseSnapshot, load_snapshot


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BASELINE_QUERY = PROJECT_ROOT / 'warehouse' / 'checks' / 'focused_olist_reconciliation.sql'
DEFAULT_SOURCE = PROJECT_ROOT / 'data' / 'raw'
DEFAULT_REPORT_DIR = PROJECT_ROOT / 'reports' / 'warehouse'
DEFAULT_DSN_ENV = 'OLIST_WAREHOUSE_DSN'
FOCUSED_BASELINE_COUNT = 11

# This order keeps referenced dimensions and orders available before child facts.
TABLE_COLUMNS = {
    'dim_date': ('calendar_date',),
    'dim_customer': ('customer_unique_id',),
    'dim_product': ('product_id', 'category_name', 'category_name_en'),
    'dim_seller': ('seller_id', 'seller_state'),
    'fact_order': (
        'order_id', 'customer_unique_id', 'source_customer_id', 'customer_state',
        'order_status', 'purchase_ts', 'purchase_date', 'approval_ts', 'carrier_handoff_ts',
        'delivered_ts', 'estimated_delivery_date', 'item_coverage_suitable',
        'unattributed_item_exclusions_exist',
    ),
    'fact_order_item': ('order_id', 'order_item_id', 'product_id', 'seller_id', 'price_brl', 'freight_brl'),
    'fact_order_payment': ('order_id', 'payment_sequential', 'payment_type', 'payment_installments', 'payment_value_brl'),
    'fact_order_review': ('order_id', 'review_observation_count', 'valid_review_count', 'review_score_sum', 'review_identity_issue'),
}
MONEY_FIELDS = {
    'fact_order_item': ('price_brl', 'freight_brl'),
    'fact_order_payment': ('payment_value_brl',),
}


class WarehouseLoadError(RuntimeError):
    """The warehouse cannot accept or reconcile the requested snapshot."""


@dataclass(frozen=True)
class LoadResult:
    batch_id: int
    source_version: str
    status: str
    table_counts: dict[str, int]
    financial_totals_brl: dict[str, Decimal]
    review_totals: dict[str, int]
    exclusions: dict[str, int]
    reconciliation: list[dict]


def check_snapshot_shape(snapshot: WarehouseSnapshot) -> None:
    if set(snapshot.tables) != set(TABLE_COLUMNS):
        raise WarehouseLoadError('The source snapshot does not contain the expected warehouse tables')
    for table_name, columns in TABLE_COLUMNS.items():
        frame = snapshot.tables[table_name]
        if not frame.columns.is_unique or set(frame.columns) != set(columns):
            raise WarehouseLoadError(f'The source columns do not match the schema for {table_name}')
    if not snapshot.source_version.strip():
        raise WarehouseLoadError('The snapshot must have a source version')


def destination(table_name: str) -> sql.Identifier:
    return sql.Identifier('warehouse', table_name)


def native_value(value):
    """Adapt nullable pandas values while preserving dates, booleans, and decimals."""
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, pd.Timestamp):
        return value.to_pydatetime()
    if isinstance(value, np.generic):
        value = value.item()
    return None if isinstance(value, float) and np.isnan(value) else value


def copy_snapshot(cursor, snapshot: WarehouseSnapshot, batch_id: int) -> None:
    for table_name, columns in TABLE_COLUMNS.items():
        is_fact = table_name.startswith('fact_')
        copy_columns = (*columns, 'load_batch_id') if is_fact else columns
        statement = sql.SQL('COPY {} ({}) FROM STDIN').format(
            destination(table_name), sql.SQL(', ').join(map(sql.Identifier, copy_columns)),
        )
        frame = snapshot.tables[table_name].loc[:, list(columns)]
        if frame.empty:
            continue
        with cursor.copy(statement) as writer:
            for source_row in frame.itertuples(index=False, name=None):
                row = tuple(native_value(value) for value in source_row)
                writer.write_row((*row, batch_id) if is_fact else row)


def check_target_counts(cursor, snapshot: WarehouseSnapshot, batch_id: int) -> dict[str, int]:
    results = {}
    for table_name in TABLE_COLUMNS:
        actual = cursor.execute(sql.SQL('SELECT COUNT(*) FROM {}').format(destination(table_name))).fetchone()[0]
        expected = len(snapshot.tables[table_name])
        if actual != expected:
            raise WarehouseLoadError(f'Row count mismatch in {table_name}: expected {expected}, found {actual}')
        if table_name.startswith('fact_'):
            foreign_batch_count = cursor.execute(
                sql.SQL('SELECT COUNT(*) FROM {} WHERE load_batch_id <> %s').format(destination(table_name)), (batch_id,),
            ).fetchone()[0]
            if foreign_batch_count:
                raise WarehouseLoadError(f'Unexpected batch attribution in {table_name}')
        results[table_name] = int(actual)
    return results


def check_financial_totals(cursor, snapshot: WarehouseSnapshot) -> dict[str, Decimal]:
    output_names = {'price_brl': 'recorded_merchandise', 'freight_brl': 'recorded_freight',
                    'payment_value_brl': 'recorded_payments'}
    totals = {}
    for table_name, fields in MONEY_FIELDS.items():
        frame = snapshot.tables[table_name]
        expressions = sql.SQL(', ').join(sql.SQL('COALESCE(SUM({}), 0)').format(sql.Identifier(field)) for field in fields)
        actual_values = cursor.execute(sql.SQL('SELECT {} FROM {}').format(expressions, destination(table_name))).fetchone()
        for field, actual in zip(fields, actual_values, strict=True):
            expected = sum((Decimal(str(value)) for value in frame[field]), Decimal('0.00'))
            if actual != expected:
                raise WarehouseLoadError(f'Exact-cent total mismatch for {table_name}.{field}')
            totals[output_names[field]] = actual
    return totals


def check_review_totals(cursor, snapshot: WarehouseSnapshot) -> dict[str, int]:
    fields = ('review_observation_count', 'valid_review_count', 'review_score_sum')
    frame = snapshot.tables['fact_order_review']
    actual = cursor.execute('''
        SELECT COALESCE(SUM(review_observation_count), 0),
               COALESCE(SUM(valid_review_count), 0), COALESCE(SUM(review_score_sum), 0),
               COUNT(*) FILTER (WHERE review_identity_issue)
        FROM warehouse.fact_order_review
    ''').fetchone()
    expected = [int(frame[field].sum()) for field in fields]
    expected.append(int(frame['review_identity_issue'].sum()))
    if tuple(expected) != actual:
        raise WarehouseLoadError('Review counts, score sum, or identity issue count do not reconcile')
    return dict(zip((*fields, 'orders_with_review_identity_issue'), expected, strict=True))


def run_reconciliation(cursor, query: str, expected_checks: int) -> list[dict]:
    raw = cursor.execute(query).fetchall()
    expected_columns = ('metric', 'actual', 'expected', 'matches')
    if tuple(field.name for field in cursor.description or ()) != expected_columns:
        raise WarehouseLoadError('The reconciliation query returned an unexpected column contract')
    records = [dict(zip(expected_columns, row, strict=True)) for row in raw]
    if len(records) != expected_checks or len({row['metric'] for row in records}) != expected_checks:
        raise WarehouseLoadError('The reconciliation query returned an unexpected metric set')
    mismatches = [row['metric'] for row in records if row['matches'] is not True]
    if mismatches:
        raise WarehouseLoadError('Warehouse reconciliation failed for: ' + ', '.join(mismatches))
    return records


def load_warehouse(connection, snapshot: WarehouseSnapshot, *, baseline_query: str | None = None,
                   expected_checks: int = FOCUSED_BASELINE_COUNT) -> LoadResult:
    """Commit an initial snapshot only after the counts, totals, and metrics reconcile."""
    check_snapshot_shape(snapshot)
    if connection.info.transaction_status != TransactionStatus.IDLE:
        raise WarehouseLoadError('The loader requires its own top-level transaction')
    if expected_checks < 1:
        raise WarehouseLoadError('At least one reconciliation metric is required')
    reconciliation_query = BASELINE_QUERY.read_text(encoding='utf-8') if baseline_query is None else baseline_query

    with connection.transaction():
        with connection.cursor() as cursor:
            cursor.execute("SET LOCAL lock_timeout = '10s'")
            cursor.execute("SET LOCAL statement_timeout = '10min'")
            targets = sql.SQL(', ').join(destination(name) for name in ('load_batch', *TABLE_COLUMNS))
            # Serialize concurrent loaders and block direct writes until the checks complete.
            cursor.execute(sql.SQL('LOCK TABLE {} IN SHARE ROW EXCLUSIVE MODE').format(targets))
            existing = cursor.execute('SELECT load_batch_id, source_version FROM warehouse.load_batch LIMIT 2').fetchall()
            if existing:
                if len(existing) != 1 or existing[0][1] != snapshot.source_version:
                    raise WarehouseLoadError('The target contains a different source snapshot; use a clean warehouse')
                batch_id = int(existing[0][0])
                status = 'already_loaded'
            else:
                for table_name in TABLE_COLUMNS:
                    populated = cursor.execute(sql.SQL('SELECT EXISTS (SELECT 1 FROM {})').format(destination(table_name))).fetchone()[0]
                    if populated:
                        raise WarehouseLoadError(f'The target contains records in {table_name} without a load batch')
                batch_id = int(cursor.execute(
                    'INSERT INTO warehouse.load_batch (source_version) VALUES (%s) RETURNING load_batch_id',
                    (snapshot.source_version,),
                ).fetchone()[0])
                copy_snapshot(cursor, snapshot, batch_id)
                status = 'loaded'

            counts = check_target_counts(cursor, snapshot, batch_id)
            totals = check_financial_totals(cursor, snapshot)
            reviews = check_review_totals(cursor, snapshot)
            checks = run_reconciliation(cursor, reconciliation_query, expected_checks)
    return LoadResult(batch_id, snapshot.source_version, status, counts, totals, reviews, dict(snapshot.exclusions), checks)


def write_load_report(result: LoadResult, folder: Path) -> None:
    """Publish aggregate evidence after database commit; include no connection details."""
    path = Path(folder)
    path.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        'batch_id': result.batch_id, 'source_version': result.source_version, 'status': result.status,
        'table_counts': result.table_counts,
        'financial_totals_brl': {name: str(value.quantize(Decimal('0.01')))
                                 for name, value in result.financial_totals_brl.items()},
        'review_totals': result.review_totals,
        'exclusions': result.exclusions,
        'focused_reconciliation': {'passed': len(result.reconciliation), 'total': len(result.reconciliation)},
    }
    with TemporaryDirectory(dir=path.parent, prefix='.warehouse-load-') as stage:
        temp = Path(stage)
        (temp / 'load_summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        with (temp / 'focused_reconciliation.csv').open('w', encoding='utf-8', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=['metric', 'actual', 'expected', 'matches'])
            writer.writeheader()
            writer.writerows(result.reconciliation)
        path.mkdir(parents=True, exist_ok=True)
        for name in ('focused_reconciliation.csv', 'load_summary.json'):
            (temp / name).replace(path / name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-dir', type=Path, default=DEFAULT_SOURCE, help='Directory containing the original Olist CSV extract')
    parser.add_argument('--report-dir', type=Path, default=DEFAULT_REPORT_DIR, help='Destination for aggregate load evidence')
    parser.add_argument('--dsn-env', default=DEFAULT_DSN_ENV, help='Name of the environment variable holding PostgreSQL connection settings')
    args = parser.parse_args()
    dsn = os.environ.get(args.dsn_env)
    if not dsn:
        parser.error(f'Set {args.dsn_env} to the connection settings for the intended warehouse database')

    try:
        with psycopg.connect(dsn, autocommit=True, connect_timeout=8, application_name='olist_warehouse_loader') as connection:
            snapshot = load_snapshot(args.source_dir)
            result = load_warehouse(connection, snapshot)
    except psycopg.OperationalError:
        parser.exit(1, 'Warehouse load failed: PostgreSQL connection or database operation unavailable. Check the server and connection settings.\n')
    except psycopg.Error as error:
        parser.exit(1, f'Warehouse load failed during a database operation (SQLSTATE {error.sqlstate or "unknown"}).\n')
    except (OSError, ValueError, WarehouseLoadError) as error:
        parser.exit(1, f'Warehouse load failed: {error}\n')

    try:
        write_load_report(result, args.report_dir)
    except OSError:
        parser.exit(1, 'The database snapshot is committed and reconciled, but the report could not be saved. Rerun with a writable report directory.\n')
    print(f'Batch {result.batch_id} {result.status}; {len(result.reconciliation)} focused reconciliation checks passed.')
    print(f'Load evidence: {args.report_dir.resolve()}')


if __name__ == '__main__':
    main()
