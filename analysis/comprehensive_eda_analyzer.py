"""Audit Olist exports or build a reconciled exploratory analysis report.

The default input is the focused Olist export in reports/visualizations/olist.
Report generation loads the local source CSVs and validates upstream populations.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import pandas as pd

from eda_commercial import merchandise_bridge
from eda_reporting import (
    DEFAULT_BASELINE, DEFAULT_COMPARISON, DEFAULT_END, DEFAULT_OUTPUT_DIR,
    DEFAULT_REFERENCE, DEFAULT_START, build_eda_report, export_eda_report,
    validate_comparison_months,
)


DEFAULT_CHART_DIR = Path(__file__).resolve().parents[1] / 'reports' / 'visualizations' / 'olist'


def expect(condition, message):
    """Check a data invariant without relying on Python's optional assert mode."""
    if not condition:
        raise ValueError(message)


def same_money(a, b):
    return math.isclose(float(a), float(b), rel_tol=0, abs_tol=0.01)


def percent(numerator, denominator):
    if denominator < 0 or not 0 <= numerator <= denominator:
        raise ValueError('Invalid percentage counts')
    return 100 * numerator / denominator if denominator else None


def review_mix_demo():
    """Use the earlier observed route mix to standardize the current means."""
    routes = pd.DataFrame({
        'route': ['Routine', 'Complex'],
        'prior_n': [100, 300], 'prior_mean': [4.8, 3.6],
        'current_n': [400, 100], 'current_mean': [4.6, 3.4],
    })
    prior_n = routes['prior_n']
    current_n = routes['current_n']
    prior = (prior_n * routes['prior_mean']).sum() / prior_n.sum()
    current = (current_n * routes['current_mean']).sum() / current_n.sum()
    prior_weights = prior_n / prior_n.sum()
    current_at_prior_mix = (prior_weights * routes['current_mean']).sum()
    results = {
        'prior_observed': float(prior),
        'current_observed': float(current),
        'current_at_prior_mix': float(current_at_prior_mix),
        'observed_change': float(current - prior),
        'change_at_prior_mix': float(current_at_prior_mix - prior),
    }
    for key, expected in {'prior_observed': 3.90, 'current_observed': 4.36,
                          'current_at_prior_mix': 3.70, 'observed_change': 0.46,
                          'change_at_prior_mix': -0.20}.items():
        expect(math.isclose(results[key], expected, abs_tol=1e-12), f'Unexpected demo result for {key}')
    return {key: round(value, 2) for key, value in results.items()}


def audit_focused_olist(folder: Path):
    """Reconcile item, order, seller, and customer metrics across report exports."""
    summary = json.loads((folder / 'chart_summary.json').read_text(encoding='utf-8'))
    scope = summary['observation_config']
    expect(summary['mode'] == 'olist' and scope['population'] == 'focused_dated_purchase_window',
           'Expected a report for the focused Olist purchase window')

    months = pd.read_csv(folder / 'monthly_chart_data.csv', parse_dates=['period'])
    categories = pd.read_csv(folder / 'category_chart_data.csv')
    bins = pd.read_csv(folder / 'price_histogram_bins.csv')
    delivery = pd.read_csv(folder / 'delivery_group_coverage.csv').set_index('punctuality_group')
    cells = pd.read_csv(folder / 'order_correlation_cells.csv').set_index(['x_variable', 'y_variable'])
    sellers = pd.read_csv(folder / 'seller_pareto_data.csv').sort_values('rank')

    # Cross-source comparisons are valid for this report's dated item scope.
    expected_items = int(summary['item_count'])
    expected_brl = float(summary['merchandise_brl'])
    expect(months['period'].is_unique and months['period'].is_monotonic_increasing,
           'The monthly calendar must be unique and sorted')
    expect(int(months['item_count'].sum()) == expected_items, 'Monthly item counts do not reconcile')
    expect(int(bins['count'].sum()) == expected_items, 'Histogram item counts do not reconcile')
    expect(same_money(months['merchandise_value'].sum(), expected_brl), 'Monthly merchandise does not reconcile')
    expect(same_money(categories['merchandise_value'].sum(), expected_brl), 'Category merchandise does not reconcile')
    expect(same_money(sellers['merchandise_value'].sum(), expected_brl), 'Seller merchandise does not reconcile')
    expect(categories['reporting_category'].is_unique, 'Category table has duplicate categories')
    expect(sellers['rank'].tolist() == list(range(1, int(summary['seller_count']) + 1)),
           'Seller ranks do not reconcile')

    delivered = int(delivery['delivered_orders'].sum())
    usable = int(delivery['usable_durations'].sum())
    expect(delivered == summary['delivered_orders'], 'Delivered order counts do not reconcile')
    expect(usable == summary['usable_durations'], 'Usable duration counts do not reconcile')
    expect(set(delivery.index) == {'On time', 'Late', 'Unknown'} and delivery.index.is_unique,
           'Punctuality groups must form the expected partition')
    late = int(delivery.loc['Late', 'delivered_orders'])
    punctuality_eligible = late + int(delivery.loc['On time', 'delivered_orders'])

    expect(cells.index.is_unique, 'Correlation table has duplicate variable pairs')
    review_count = int(cells.loc[('average_review_score', 'average_review_score'), 'pair_count'])
    paired = int(cells.loc[('delivery_days', 'average_review_score'), 'pair_count'])
    expect(paired == summary['complete_scatter_pairs'], 'Complete pairs differ from the chart summary')
    expect(paired <= min(usable, review_count) and review_count <= delivered,
           'Review and duration eligibility counts are inconsistent')
    coefficient = float(cells.loc[('delivery_days', 'average_review_score'), 'coefficient'])
    method = summary['correlation_method']
    expect(method in {'pearson', 'spearman'}, 'Unknown correlation method in chart summary')
    expect(math.isclose(coefficient, summary[f'duration_review_{method}'], abs_tol=1e-12),
           'Duration–review coefficient differs from the chart summary')

    cumulative = sellers['merchandise_value'].cumsum() / expected_brl * 100
    first_80 = int(sellers.loc[cumulative.ge(80 - 1e-10), 'rank'].iloc[0])
    expect(first_80 == summary['sellers_to_80_pct'], 'Seller concentration crossing does not reconcile')
    customers = int(summary['rfm_customers'])
    repeat = int(summary['repeat_customers'])
    expect(customers == int(summary['one_purchase_customers']) + repeat, 'Customer counts do not reconcile')
    peak = months.loc[months['merchandise_value'].idxmax()]
    observed_months = int(months['has_dated_items'].sum())
    verified_months = int(months['verified_comparable'].sum())
    october = months.loc[months['period'].eq(pd.Timestamp('2017-10-01'))]
    november = months.loc[months['period'].eq(pd.Timestamp('2017-11-01'))]
    bridge = None
    if len(october) and len(november) and october['merchandise_value'].notna().all() and november['merchandise_value'].notna().all():
        before, after = october.iloc[0], november.iloc[0]
        bridge = merchandise_bridge(before.item_count, before.merchandise_value,
                                    after.item_count, after.merchandise_value)

    return {
        'purchase_window': f"{scope['start'][:10]} to {scope['exclusive_end'][:10]} (end excluded)",
        'eligible_items': expected_items,
        'recorded_merchandise_brl': round(expected_brl, 2),
        'observed_months': observed_months,
        'verified_comparable_months': verified_months,
        'peak_observed_month': peak['period'].strftime('%Y-%m'),
        'peak_observed_merchandise_brl': round(float(peak['merchandise_value']), 2),
        'october_to_november_2017_merchandise_bridge': bridge,
        'delivered_orders': delivered,
        'usable_durations': usable,
        'reviewed_orders': review_count,
        'paired_duration_review_orders': paired,
        'pair_coverage_pct_of_delivered_orders': percent(paired, delivered),
        'late_orders': late,
        'punctuality_eligible_orders': punctuality_eligible,
        'observed_late_rate_pct': percent(late, punctuality_eligible),
        'duration_review_correlation_method': method,
        'duration_review_correlation': coefficient,
        'sellers_to_80_pct': first_80,
        'eligible_rfm_customers': customers,
        'observed_repeat_customers': repeat,
        'observed_repeat_pct': percent(repeat, customers),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--demo', action='store_true', help='Calculate route-mix effects using synthetic data')
    modes.add_argument('--test', action='store_true', help='Validate report calculations without raw source files')
    modes.add_argument('--build-report', action='store_true', help='Build the findings packet from local Olist source data')
    parser.add_argument('--chart-dir', type=Path, default=DEFAULT_CHART_DIR,
                        help='Directory containing the focused Olist visualization exports')
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR, help='Destination for the findings packet')
    parser.add_argument('--start', default=DEFAULT_START, help='Included purchase date (YYYY-MM-DD)')
    parser.add_argument('--end', default=DEFAULT_END, help='Excluded purchase date (YYYY-MM-DD)')
    parser.add_argument('--snapshot', help='Excluded RFM cutoff date, defaults to --end')
    parser.add_argument('--baseline-month', default=DEFAULT_BASELINE, help='Baseline purchase month (YYYY-MM)')
    parser.add_argument('--comparison-month', default=DEFAULT_COMPARISON, help='Comparison purchase month (YYYY-MM)')
    parser.add_argument('--reference-month', default=DEFAULT_REFERENCE, help='Independent reference purchase month (YYYY-MM)')
    parser.add_argument('--min-state-comparisons', type=int, default=30,
                        help='Minimum punctuality-eligible deliveries in each state and comparison month')
    args = parser.parse_args()
    if args.test:
        from test_eda_reporting import run_tests

        run_tests()
        return
    if args.build_report:
        from statistical_performance_analyzer import load_statistical_inputs

        if args.min_state_comparisons < 1:
            parser.error('--min-state-comparisons must be positive')
        validate_comparison_months({'start': args.start, 'exclusive_end': args.end}, args.baseline_month,
                                   args.comparison_month, args.reference_month)
        inputs = load_statistical_inputs(args.start, args.end, args.snapshot or args.end)
        report = build_eda_report(inputs, baseline_month=args.baseline_month, comparison_month=args.comparison_month,
                                  reference_month=args.reference_month, min_comparisons=args.min_state_comparisons)
        export_eda_report(report, args.output_dir)
        print(f'Findings and supporting tables: {args.output_dir.resolve()}')
        return
    data = review_mix_demo() if args.demo else audit_focused_olist(args.chart_dir)
    label = 'synthetic_route_mix' if args.demo else 'focused_olist_report_audit'
    print(json.dumps({label: data}, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
