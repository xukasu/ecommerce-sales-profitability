"""Audit Olist reporting tables and quantify changes in population mix.

The default input is the focused Olist export in reports/visualizations/olist.
The synthetic mode validates route-mix calculations without raw source files.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import pandas as pd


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


def merchandise_bridge(prior_items, prior_brl, current_items, current_brl):
    """Break the observed change into item-count and average-value components."""
    if prior_items <= 0 or current_items <= 0:
        raise ValueError('Both months must have positive eligible item counts')
    prior_average = prior_brl / prior_items
    current_average = current_brl / current_items
    quantity_term = (current_items - prior_items) * prior_average
    average_value_term = current_items * (current_average - prior_average)
    total_change = current_brl - prior_brl
    expect(same_money(quantity_term + average_value_term, total_change), 'Merchandise bridge does not reconcile')
    return {'item_count_term_brl': round(float(quantity_term), 2),
            'average_item_value_term_brl': round(float(average_value_term), 2),
            'observed_change_brl': round(float(total_change), 2)}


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
    parser.add_argument('--demo', action='store_true', help='Calculate route-mix effects using synthetic data')
    parser.add_argument('--chart-dir', type=Path, default=DEFAULT_CHART_DIR,
                        help='Directory containing the focused Olist visualization exports')
    args = parser.parse_args()
    data = review_mix_demo() if args.demo else audit_focused_olist(args.chart_dir)
    label = 'synthetic_route_mix' if args.demo else 'focused_olist_report_audit'
    print(json.dumps({label: data}, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
