"""Regression tests for financial reconciliation and state-mix comparisons."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd

from eda_commercial import analyze_commercial, merchandise_bridge
from eda_fulfillment import analyze_fulfillment, standardize_state_mix
from eda_reporting import (
    FILE_NAMES, build_eda_report, export_eda_report,
    summarize_customer_frequency, validate_comparison_months,
)
from statistical_performance_analyzer import commercial_summary
from temporal_performance_analyzer import build_temporal_analysis, build_test_datasets
from visual_performance_analyzer import production_monthly


def reconciled_inputs():
    items, orders = build_test_datasets()
    items['reporting_category'] = ['Books', 'Books', 'Electronics', 'Books', None, 'Electronics', 'Books', 'Books']
    orders['customer_state'] = ['SP', 'RJ', 'SP', 'RJ', 'RJ', 'SP', 'SP', None]
    start, end = '2018-01-01', '2018-04-01'
    temporal = build_temporal_analysis(items, orders, start, end, end)
    items = temporal['temporal_items'].loc[lambda frame: frame['purchase_in_window']].copy()
    orders = temporal['temporal_orders'].loc[lambda frame: frame['purchase_in_window']].copy()
    return {
        'items': items, 'orders': orders, 'seller_summary': commercial_summary(items, 'seller_id'),
        'rfm': temporal['rfm'], 'rfm_population': temporal['rfm_audit']['population'],
        'upstream_reconciliation': temporal['reconciliation'],
        'observation_config': {'population': 'focused_dated_purchase_window', 'start': start,
                               'exclusive_end': end, 'rfm_exclusive_snapshot': end,
                               'coverage_confirmed': False, 'undated_item_count': 1},
    }


def disposition_counts():
    return pd.DataFrame({
        'purchase_month': ['2018-01', '2018-01', '2018-02', '2018-02'],
        'customer_state': ['SP', 'RJ', 'SP', 'RJ'],
        'punctuality_eligible_orders': [100, 300, 400, 100],
        'late_orders': [10, 90, 48, 32],
    })


def build_fixture_report(inputs, min_comparisons=1):
    return build_eda_report(inputs, baseline_month='2018-01', comparison_month='2018-02',
                            reference_month='2018-03', min_comparisons=min_comparisons)


class EdaReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.inputs = reconciled_inputs()
        cls.report = build_fixture_report(cls.inputs)

    def test_merchandise_bridge(self):
        self.assertEqual(merchandise_bridge(10, 100, 15, 120),
                         {'item_count_term_brl': 50, 'average_item_value_term_brl': -30, 'observed_change_brl': 20})
        with self.assertRaises(ValueError):
            merchandise_bridge(0, 0, 15, 120)

    def test_category_amounts_include_unknown(self):
        commercial = self.report['summary']['commercial']
        self.assertEqual((commercial['item_count'], commercial['merchandise_brl']), (7, 1000))
        categories = self.report['tables']['category_change'].set_index('reporting_category')
        self.assertEqual(categories.loc['Unknown category', 'merchandise_change_brl'], 80)
        self.assertEqual(categories['merchandise_change_brl'].sum(), 30)

    def test_monthly_offsets_fail_even_when_total_matches(self):
        monthly = production_monthly(self.inputs).copy()
        monthly.loc[0, 'merchandise_value'] += 5
        monthly.loc[1, 'merchandise_value'] -= 5
        with self.assertRaises(ValueError):
            analyze_commercial(self.inputs['items'], monthly, self.inputs['seller_summary'], '2018-01', '2018-02')

    def test_seller_offsets_fail_even_when_total_matches(self):
        sellers = self.inputs['seller_summary'].copy()
        sellers.loc[0, 'merchandise_value'] += 5
        sellers.loc[1, 'merchandise_value'] -= 5
        with self.assertRaises(ValueError):
            analyze_commercial(self.inputs['items'], production_monthly(self.inputs), sellers, '2018-01', '2018-02')

    def test_partial_comparison_month_is_rejected(self):
        scope = {'start': '2018-01-02', 'exclusive_end': '2018-04-01'}
        with self.assertRaisesRegex(ValueError, 'complete calendar month'):
            validate_comparison_months(scope, '2018-01', '2018-02', '2018-03')

    def test_comparison_months_are_strict_and_distinct(self):
        scope = self.inputs['observation_config']
        for months in [('2018-1', '2018-02', '2018-03'), ('2018-01', '2018-02', '2018-02'),
                       ('2018-02', '2018-01', '2018-03')]:
            with self.subTest(months=months), self.assertRaises(ValueError):
                validate_comparison_months(scope, *months)

    def test_fulfillment_filters_and_coverage(self):
        monthly = self.report['tables']['fulfillment_monthly'].set_index('purchase_month')
        self.assertEqual(monthly.loc['2018-01', 'late_rate_pct'], 50)
        self.assertEqual(monthly.loc['2018-02', 'delivered_orders'], 1)
        self.assertEqual(monthly.loc['2018-03', 'delivered_orders'], 2)
        self.assertEqual(monthly.loc['2018-03', 'reviewed_orders'], 2)
        self.assertEqual(monthly.loc['2018-03', 'paired_duration_review_orders'], 0)
        self.assertTrue(pd.isna(monthly.loc['2018-03', 'late_rate_pct']))

    def test_duplicate_order_rejected(self):
        orders = self.inputs['orders']
        repeated = pd.concat([orders, orders.iloc[:1]], ignore_index=True)
        with self.assertRaises(ValueError):
            analyze_fulfillment(repeated, '2018-01', '2018-02')

    def test_fixed_mix_detects_composition_reversal(self):
        detail, result = standardize_state_mix(disposition_counts(), '2018-01', '2018-02', 30)
        self.assertAlmostEqual(result['baseline_supported_late_rate_pct'], 25)
        self.assertAlmostEqual(result['comparison_supported_late_rate_pct'], 16)
        self.assertAlmostEqual(result['comparison_at_baseline_mix_pct'], 27)
        self.assertAlmostEqual(result['within_state_change_pp'], 2)
        self.assertAlmostEqual(result['mix_change_pp'], -11)
        self.assertAlmostEqual(detail['within_state_contribution_pp'].sum(), 2)

    def test_unknown_and_sparse_states_affect_coverage_only(self):
        counts = pd.concat([disposition_counts(), pd.DataFrame({
            'purchase_month': ['2018-01', '2018-02', '2018-02'], 'customer_state': ['Unknown', 'Unknown', 'MG'],
            'punctuality_eligible_orders': [40, 50, 80], 'late_orders': [4, 5, 8],
        })], ignore_index=True)
        detail, summary = standardize_state_mix(counts, '2018-01', '2018-02', 30)
        self.assertEqual(summary['supported_states'], 2)
        self.assertAlmostEqual(summary['baseline_coverage_pct'], 400 / 440 * 100)
        self.assertAlmostEqual(summary['comparison_coverage_pct'], 500 / 630 * 100)
        self.assertEqual(set(detail.loc[detail['supported'], 'customer_state']), {'SP', 'RJ'})

    def test_empty_support_is_unavailable(self):
        _, summary = standardize_state_mix(disposition_counts(), '2018-01', '2018-02', 500)
        self.assertEqual(summary['supported_states'], 0)
        self.assertTrue(pd.isna(summary['comparison_at_baseline_mix_pct']))
        report = build_fixture_report(self.inputs, 500)
        self.assertIsNone(report['summary']['validation']['state_mix_decomposition'])

    def test_customer_frequency_reconciles_by_identity(self):
        customer = self.report['summary']['customers']
        self.assertEqual((customer['eligible_customers'], customer['eligible_purchases'], customer['repeat_customers']), (3, 5, 2))
        altered = self.inputs['rfm'].copy()
        altered.loc[0, 'frequency'] -= 1
        altered.loc[2, 'frequency'] += 1
        with self.assertRaisesRegex(ValueError, 'frequencies do not reconcile'):
            summarize_customer_frequency(altered, self.inputs['rfm_population'])

    def test_failed_upstream_validation_stops_build(self):
        with self.assertRaisesRegex(ValueError, 'Upstream reconciliation'):
            build_eda_report({'upstream_reconciliation': {'all_passed': False}})

    def test_metric_catalog_tracks_source_and_population_window(self):
        catalog = self.report['tables']['metric_catalog'].set_index('metric')
        self.assertTrue(catalog['source'].notna().all())
        self.assertTrue(catalog['grain'].notna().all())
        self.assertEqual(catalog.loc['state_standardized_late_rate', 'window'], '2018-01 and 2018-02 by purchase month')
        self.assertEqual(catalog.loc['observed_repeat_purchase_rate', 'window'], '[2018-01-01, 2018-04-01) by purchase date')

    def test_export_packet_resolves_evidence_links(self):
        with TemporaryDirectory() as directory:
            output_dir = Path(directory) / 'eda'
            export_eda_report(self.report, output_dir)
            expected = {*FILE_NAMES.values(), 'findings.md', 'summary.json'}
            self.assertEqual({file.name for file in output_dir.iterdir()}, expected)
            findings = (output_dir / 'findings.md').read_text(encoding='utf-8')
            for filename in [*FILE_NAMES.values(), 'summary.json']:
                self.assertIn(f']({filename})', findings)
            data = json.loads((output_dir / 'summary.json').read_text(encoding='utf-8'))
            self.assertEqual(data['delivery']['paired_duration_review_orders'], 3)
            self.assertIsNone(data['comparison_months'][2]['late_rate_pct'])
            self.assertTrue(all(data['validation'].values()))


def run_tests():
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(EdaReportTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise SystemExit(1)
