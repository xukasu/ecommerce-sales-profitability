"""Verify loader contracts and optionally exercise a dedicated PostgreSQL target."""
from datetime import date, datetime
from decimal import Decimal
import csv
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd
import psycopg
from psycopg import sql

from warehouse_loader import (
    LoadResult, TABLE_COLUMNS, WarehouseLoadError, check_snapshot_shape, load_warehouse,
    native_value, write_load_report,
)
from warehouse_source import WarehouseSnapshot


def fixture_snapshot(source_version='warehouse-loader-fixture-v1'):
    purchase_date = date(2018, 2, 3)
    records = {
        'dim_date': [(purchase_date,)],
        'dim_customer': [('customer-key',)],
        'dim_product': [('product-key', 'moveis', 'furniture')],
        'dim_seller': [('seller-key', 'SP')],
        'fact_order': [(
            'order-key', 'customer-key', 'source-customer-key', 'RJ', 'delivered',
            pd.Timestamp('2018-02-03 13:00'), purchase_date, pd.NaT, pd.NaT,
            pd.Timestamp('2018-02-07 11:00'), date(2018, 2, 8), True, False,
        )],
        'fact_order_item': [('order-key', 1, 'product-key', 'seller-key', Decimal('10.01'), Decimal('1.02'))],
        'fact_order_payment': [('order-key', 1, None, 0, Decimal('11.03'))],
        'fact_order_review': [('order-key', 2, 1, 4, True)],
    }
    return WarehouseSnapshot(source_version, {
        name: pd.DataFrame.from_records(records[name], columns=columns)
        for name, columns in TABLE_COLUMNS.items()
    }, {'unmatched_orders': 0})


class WarehouseLoaderTests(unittest.TestCase):
    def test_copy_adaptation_preserves_dates_money_and_missing_values(self):
        for value in (None, pd.NA, pd.NaT, np.float64('nan')):
            with self.subTest(value=value):
                self.assertIsNone(native_value(value))
        self.assertIs(type(native_value(np.int64(0))), int)
        self.assertIs(native_value(np.bool_(False)), False)
        self.assertEqual(native_value(pd.Timestamp('2018-02-03 13:00')), datetime(2018, 2, 3, 13))
        self.assertIs(type(native_value(date(2018, 2, 3))), date)
        self.assertIs(type(native_value(Decimal('10.01'))), Decimal)

    def test_rejects_wrong_snapshot_columns_and_missing_version(self):
        valid = fixture_snapshot()
        check_snapshot_shape(valid)
        self.assertRaisesRegex(WarehouseLoadError, 'source version', check_snapshot_shape, fixture_snapshot(' '))
        broken = dict(valid.tables)
        broken['dim_date'] = pd.DataFrame(columns=['calendar_date', 'calendar_date'])
        with self.assertRaisesRegex(WarehouseLoadError, 'schema for dim_date'):
            check_snapshot_shape(WarehouseSnapshot(valid.source_version, broken, {}))
        del broken['dim_date']
        with self.assertRaisesRegex(WarehouseLoadError, 'expected warehouse tables'):
            check_snapshot_shape(WarehouseSnapshot(valid.source_version, broken, {}))

    def test_report_preserves_exact_cents_and_publishes_check_evidence(self):
        result = LoadResult(
            2, 'fixture', 'loaded', {'fact_order_item': 1}, {'recorded_merchandise': Decimal('10.00')},
            {'valid_review_count': 1}, {'unmatched_orders': 0},
            [{'metric': 'items', 'actual': 1, 'expected': 1, 'matches': True}],
        )
        with TemporaryDirectory() as temp:
            target = Path(temp) / 'warehouse'
            write_load_report(result, target)
            summary = json.loads((target / 'load_summary.json').read_text(encoding='utf-8'))
            with (target / 'focused_reconciliation.csv').open(encoding='utf-8', newline='') as file:
                evidence = list(csv.DictReader(file))
        self.assertEqual(summary['financial_totals_brl'], {'recorded_merchandise': '10.00'})
        self.assertEqual(summary['focused_reconciliation'], {'passed': 1, 'total': 1})
        self.assertEqual(evidence, [{'metric': 'items', 'actual': '1', 'expected': '1', 'matches': 'True'}])

    @unittest.skipUnless(os.environ.get('OLIST_WAREHOUSE_TEST_DSN'), 'A dedicated PostgreSQL test database is optional')
    def test_failed_check_rolls_back_and_verified_load_is_idempotent(self):
        baseline = '''
            SELECT 'items' AS metric, COUNT(*) AS actual, 1 AS expected, COUNT(*) = 1 AS matches
            FROM warehouse.fact_order_item
        '''
        failing_baseline = baseline.replace('COUNT(*) = 1', 'COUNT(*) = 2')
        snapshot = fixture_snapshot()
        with psycopg.connect(os.environ['OLIST_WAREHOUSE_TEST_DSN'], autocommit=True) as connection:
            self.assertEqual(connection.info.dbname, 'olist_warehouse_test', 'Use the dedicated warehouse test database')
            for table in ('load_batch', *TABLE_COLUMNS):
                query = sql.SQL('SELECT COUNT(*) FROM {}').format(sql.Identifier('warehouse', table))
                self.assertEqual(connection.execute(query).fetchone()[0], 0, f'Test database has existing rows in {table}')
            with self.assertRaisesRegex(WarehouseLoadError, 'reconciliation failed for: items'):
                load_warehouse(connection, snapshot, baseline_query=failing_baseline, expected_checks=1)
            for table in ('load_batch', *TABLE_COLUMNS):
                query = sql.SQL('SELECT COUNT(*) FROM {}').format(sql.Identifier('warehouse', table))
                self.assertEqual(connection.execute(query).fetchone()[0], 0, table)

            loaded = load_warehouse(connection, snapshot, baseline_query=baseline, expected_checks=1)
            self.assertEqual(loaded.status, 'loaded')
            self.assertEqual(loaded.table_counts, dict.fromkeys(TABLE_COLUMNS, 1))
            self.assertEqual(loaded.financial_totals_brl, {
                'recorded_merchandise': Decimal('10.01'), 'recorded_freight': Decimal('1.02'),
                'recorded_payments': Decimal('11.03'),
            })
            self.assertEqual(loaded.review_totals, {
                'review_observation_count': 2, 'valid_review_count': 1,
                'review_score_sum': 4, 'orders_with_review_identity_issue': 1,
            })
            rerun = load_warehouse(connection, snapshot, baseline_query=baseline, expected_checks=1)
            self.assertEqual(rerun.status, 'already_loaded')
            self.assertEqual(rerun.batch_id, loaded.batch_id)
            with self.assertRaisesRegex(WarehouseLoadError, 'different source snapshot'):
                load_warehouse(connection, fixture_snapshot('different'), baseline_query=baseline, expected_checks=1)
            batches = connection.execute('SELECT source_version FROM warehouse.load_batch').fetchall()
            self.assertEqual(batches, [(snapshot.source_version,)])
            self.assertEqual(connection.execute('SELECT COUNT(*) FROM warehouse.fact_order_item').fetchone()[0], 1)


if __name__ == '__main__':
    unittest.main()
