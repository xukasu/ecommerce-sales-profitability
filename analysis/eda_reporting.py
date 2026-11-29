"""Assemble and publish reconciled commercial, fulfillment, and customer findings."""
from __future__ import annotations

import json
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import pandas as pd

from eda_commercial import analyze_commercial
from eda_fulfillment import analyze_fulfillment
from statistical_performance_analyzer import (
    analyze_numeric_relationship,
    clean_aligned,
    validate_statistical_inputs,
)


DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parents[1] / 'reports' / 'eda'
DEFAULT_START = '2017-01-01'
DEFAULT_END = '2018-09-01'
DEFAULT_BASELINE = '2017-10'
DEFAULT_COMPARISON = '2017-11'
DEFAULT_REFERENCE = '2018-03'


FILE_NAMES = {
    'metric_catalog': 'metric_catalog.csv',
    'commercial_monthly': 'commercial_monthly.csv',
    'category_summary': 'category_summary.csv',
    'category_change': 'category_change.csv',
    'fulfillment_monthly': 'fulfillment_monthly.csv',
    'fulfillment_by_state': 'fulfillment_by_state.csv',
    'state_mix': 'state_mix.csv',
    'state_mix_sensitivity': 'state_mix_sensitivity.csv',
    'customer_frequency': 'customer_frequency.csv',
}


def finite_or_none(value):
    """Represent an unavailable numeric result as JSON null."""
    return float(value) if pd.notna(value) and math.isfinite(value) else None


def rate(numerator: int, denominator: int) -> float | None:
    return numerator / denominator * 100 if denominator else None


def validate_comparison_months(scope: dict, baseline: str, comparison: str, reference: str) -> None:
    periods = []
    for value in (baseline, comparison, reference):
        if not re.fullmatch(r'\d{4}-(0[1-9]|1[0-2])', value):
            raise ValueError(f'Expected a month in YYYY-MM format: {value!r}')
        periods.append(pd.Period(value, freq='M'))
    if periods[0] >= periods[1] or len(set(periods)) != len(periods):
        raise ValueError('Choose distinct months with the baseline before the comparison')

    start = pd.Timestamp(scope['start'])
    end = pd.Timestamp(scope['exclusive_end'])
    for period in periods:
        if start > period.start_time or (period + 1).start_time > end:
            raise ValueError(f'The purchase window does not contain the complete calendar month {period}')


def summarize_customer_frequency(rfm: pd.DataFrame, population: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Reconcile each customer's frequency to their distinct eligible orders."""
    count_by_customer = rfm.set_index('customer_unique_id')['frequency']
    if count_by_customer.index.hasnans or not count_by_customer.index.is_unique:
        raise ValueError('RFM customer IDs must be unique and known')
    counts = clean_aligned(count_by_customer, minimum=1)
    if counts.isna().any() or not counts.mod(1).eq(0).all():
        raise ValueError('RFM frequency must be a positive whole number for every eligible customer')
    if population['order_id'].isna().any() or not population['order_id'].is_unique:
        raise ValueError('Eligible RFM purchases must have unique, known order IDs')
    expected = population.groupby('customer_unique_id', observed=True)['order_id'].nunique()
    if set(counts.index) != set(expected.index) or not counts.eq(expected.reindex(counts.index)).all():
        raise ValueError('RFM customer frequencies do not reconcile to distinct eligible orders')
    frequency = counts.astype(int).value_counts().sort_index().rename_axis('eligible_purchases').reset_index(name='customers')
    repeat_customers = int(counts.ge(2).sum())
    return frequency, {
        'eligible_customers': len(counts),
        'eligible_purchases': len(population),
        'one_purchase_customers': int(counts.eq(1).sum()),
        'repeat_customers': repeat_customers,
        'observed_repeat_rate_pct': rate(repeat_customers, len(counts)),
    }


def summarize_delivery(orders: pd.DataFrame, monthly: pd.DataFrame) -> dict:
    """Reconcile full-window outcome eligibility with its monthly partitions."""
    delivered = orders.loc[orders['order_status'].eq('delivered').fillna(False)].copy()
    delivered['delivery_days'] = clean_aligned(delivered['delivery_days'], minimum=0)
    delivered['average_review_score'] = clean_aligned(delivered['average_review_score'], minimum=1, maximum=5)
    relationship = analyze_numeric_relationship(delivered, 'delivery_days', 'average_review_score')
    eligible = int(delivered['on_time_delivery'].notna().sum())
    late = int(delivered['on_time_delivery'].eq(False).sum())
    durations = int(delivered['delivery_days'].count())
    reviews = int(delivered['average_review_score'].count())
    pairs = relationship['valid_pair_count']
    checks = {
        'delivered_orders': len(delivered), 'punctuality_eligible_orders': eligible,
        'late_orders': late, 'usable_durations': durations, 'reviewed_orders': reviews,
        'paired_duration_review_orders': pairs,
    }
    for key, expected in checks.items():
        if int(monthly[key].sum()) != expected:
            raise ValueError(f'Monthly fulfillment does not reconcile for {key}')

    return {
        **checks,
        'late_rate_pct': rate(late, eligible),
        'punctuality_coverage_pct': rate(eligible, len(delivered)),
        'review_coverage_pct': rate(reviews, len(delivered)),
        'pair_coverage_pct': rate(pairs, len(delivered)),
        'median_delivery_days': finite_or_none(delivered['delivery_days'].median()) if durations else None,
        'p95_delivery_days': finite_or_none(delivered['delivery_days'].quantile(.95)) if durations else None,
        'duration_review_pearson': finite_or_none(relationship['pearson_correlation']),
        'duration_review_spearman': finite_or_none(relationship['spearman_correlation']),
    }


def metric_catalog(scope: dict, baseline_month: str, comparison_month: str) -> pd.DataFrame:
    columns = ['metric', 'grain', 'unit', 'numerator_or_statistic', 'denominator_or_population', 'eligibility']
    catalog = pd.DataFrame([
        ('eligible_items', 'order item', 'items', 'Count eligible item rows', 'All selected eligible items', 'Dated purchase in the purchase window'),
        ('recorded_merchandise', 'order item', 'BRL', 'Sum recorded item price', 'All selected eligible items', 'Excludes freight; keep unclassified items in the total'),
        ('average_item_value', 'order item', 'BRL per item', 'Recorded merchandise', 'Eligible item count', 'Same scope in the numerator and denominator'),
        ('late_delivery_rate', 'delivered order', 'percent', 'Orders delivered after the estimated calendar date', 'Delivered orders with known punctuality', 'Valid delivery duration and a valid delivery estimate'),
        ('delivery_duration_percentile', 'delivered order', 'days', 'Quantile of purchase-to-delivery duration', 'Delivered orders with usable duration', 'Finite nonnegative durations; linear interpolation'),
        ('review_coverage', 'delivered order', 'percent', 'Orders with a usable review score', 'All delivered orders', 'Order-average review score within [1, 5]'),
        ('duration_review_correlation', 'delivered order', 'coefficient', 'Pearson or Spearman correlation', 'Same complete duration and review pairs', 'At least three complete pairs and nonconstant variables'),
        ('seller_80_percent_crossing', 'seller', 'sellers', 'First ranked position to reach 80% of recorded merchandise', 'All observed sellers', 'Positive merchandise total; rank by recorded merchandise'),
        ('observed_repeat_purchase_rate', 'customer', 'percent', 'Customers with at least two eligible orders', 'Customers with at least one eligible order', 'Known customer; delivered purchase before the exclusive snapshot'),
        ('state_standardized_late_rate', 'delivered order', 'percent', 'Comparison-state rates weighted by baseline-state shares', 'Known states with minimum comparisons in both months', 'Use punctuality-eligible orders; report coverage and threshold sensitivity'),
    ], columns=columns)
    sources = {
        'eligible_items': 'Validated order items; commercial_monthly.csv',
        'recorded_merchandise': 'Validated order items; category_summary.csv',
        'average_item_value': 'Validated order items; commercial_monthly.csv',
        'late_delivery_rate': 'Validated order dates; fulfillment_monthly.csv',
        'delivery_duration_percentile': 'Validated order dates; fulfillment_monthly.csv',
        'review_coverage': 'Integrated order reviews; fulfillment_monthly.csv',
        'duration_review_correlation': 'Integrated delivery and review pairs; summary.json',
        'seller_80_percent_crossing': 'Reconciled seller aggregates; summary.json',
        'observed_repeat_purchase_rate': 'Reconciled RFM purchases; customer_frequency.csv',
        'state_standardized_late_rate': 'Validated order dates and customer state; state_mix_sensitivity.csv',
    }
    start = scope['start'][:10]
    catalog['window'] = f"[{start}, {scope['exclusive_end'][:10]}) by purchase date"
    catalog.loc[catalog['metric'].eq('observed_repeat_purchase_rate'), 'window'] = (
        f"[{start}, {scope['rfm_exclusive_snapshot'][:10]}) by purchase date"
    )
    catalog.loc[catalog['metric'].eq('state_standardized_late_rate'), 'window'] = (
        f'{baseline_month} and {comparison_month} by purchase month'
    )
    catalog['source'] = catalog['metric'].map(sources)
    return catalog


def build_eda_report(inputs: dict, *, baseline_month=DEFAULT_BASELINE, comparison_month=DEFAULT_COMPARISON,
                     reference_month=DEFAULT_REFERENCE, min_comparisons=30) -> dict:
    """Build the publication tables from validated upstream populations."""
    from visual_performance_analyzer import production_monthly

    if inputs['upstream_reconciliation']['all_passed'] is not True:
        raise ValueError('Upstream reconciliation must pass before building the report')
    validate_statistical_inputs(inputs)
    scope = inputs['observation_config']
    if scope['population'] != 'focused_dated_purchase_window':
        raise ValueError('The comparison requires a dated purchase window')
    validate_comparison_months(scope, baseline_month, comparison_month, reference_month)

    commercial = analyze_commercial(inputs['items'], production_monthly(inputs), inputs['seller_summary'],
                                    baseline_month, comparison_month)
    fulfillment = analyze_fulfillment(inputs['orders'], baseline_month, comparison_month, min_comparisons)
    frequency, customer_summary = summarize_customer_frequency(inputs['rfm'], inputs['rfm_population'])
    delivery_summary = summarize_delivery(inputs['orders'], fulfillment['monthly'])

    compare_months = [baseline_month, comparison_month, reference_month]
    outcomes = fulfillment['monthly'].set_index('purchase_month')
    amounts = commercial['monthly'].set_index('purchase_month')
    if not outcomes.index.is_unique or not amounts.index.is_unique:
        raise ValueError('Monthly tables must have one row per purchase month')
    comparison = []
    for month in compare_months:
        row = outcomes.loc[month] if month in outcomes.index else None
        amount = amounts.loc[month]
        comparison.append({
            'month': month,
            'recorded_merchandise_brl': finite_or_none(amount['merchandise_value']) if bool(amount['has_dated_items']) else None,
            'eligible_items': int(amount['item_count']),
            'delivered_orders': int(row['delivered_orders']) if row is not None else 0,
            'late_orders': int(row['late_orders']) if row is not None else 0,
            'punctuality_eligible_orders': int(row['punctuality_eligible_orders']) if row is not None else 0,
            'late_rate_pct': finite_or_none(row['late_rate_pct']) if row is not None else None,
            'p90_delivery_days': finite_or_none(row['p90_delivery_days']) if row is not None else None,
        })
    baseline, recent, _ = comparison
    observed_late_change = (recent['late_rate_pct'] - baseline['late_rate_pct']
                            if recent['late_rate_pct'] is not None and baseline['late_rate_pct'] is not None else None)
    primary = fulfillment['sensitivity'].loc[lambda frame: frame['min_comparisons'].eq(min_comparisons)].iloc[0]
    primary_mix = {column: finite_or_none(primary[column]) for column in (
        'baseline_coverage_pct', 'comparison_coverage_pct',
        'baseline_supported_late_rate_pct', 'comparison_supported_late_rate_pct',
        'comparison_at_baseline_mix_pct', 'within_state_change_pp', 'mix_change_pp', 'supported_observed_change_pp',
    )}
    primary_mix.update(min_comparisons=min_comparisons, supported_states=int(primary['supported_states']))
    # Check the identity independently of the threshold-specific summary renderer.
    components = [primary_mix[key] for key in ('within_state_change_pp', 'mix_change_pp', 'supported_observed_change_pp')]
    has_decomposition = all(value is not None for value in components)
    if has_decomposition and not math.isclose(
        components[0] + components[1], components[2], rel_tol=0, abs_tol=1e-9,
    ):
        raise ValueError('Primary state-mix components do not reconcile')

    summary = {
        'scope': scope,
        'commercial': {key: commercial[key] for key in ('item_count', 'merchandise_brl', 'observed_months',
                       'verified_months', 'peak_month', 'peak_merchandise_brl', 'bridge', 'sellers')},
        'delivery': delivery_summary,
        'customers': customer_summary,
        'comparison_months': comparison,
        'observed_late_rate_change_pp': observed_late_change,
        'state_mix_primary': primary_mix,
        'validation': {'upstream_reconciliation': True, 'commercial_totals': True,
                       'fulfillment_counts': True, 'customer_frequency': True,
                       'state_mix_decomposition': True if has_decomposition else None},
    }
    return {
        'summary': summary,
        'tables': {'metric_catalog': metric_catalog(scope, baseline_month, comparison_month),
                   'commercial_monthly': commercial['monthly'],
                   'category_summary': commercial['category_summary'], 'category_change': commercial['category_change'],
                   'fulfillment_monthly': fulfillment['monthly'], 'fulfillment_by_state': fulfillment['state_monthly'],
                   'state_mix': fulfillment['state_mix'], 'state_mix_sensitivity': fulfillment['sensitivity'],
                   'customer_frequency': frequency},
    }


def format_number(value, digits=2, suffix='') -> str:
    return f'{value:,.{digits}f}{suffix}' if value is not None else 'Unavailable'


def format_money(value) -> str:
    if value is None:
        return 'Unavailable'
    return f"{'−' if value < 0 else ''}R${abs(value):,.2f}"


def render_findings(report: dict) -> str:
    summary = report['summary']
    scope, commercial, delivery, customers = (summary[key] for key in ('scope', 'commercial', 'delivery', 'customers'))
    baseline, recent, reference = summary['comparison_months']
    mix = summary['state_mix_primary']
    bridge = commercial['bridge']
    category_change = report['tables']['category_change']
    top_gains = category_change.loc[category_change['merchandise_change_brl'].gt(0)].nlargest(3, 'merchandise_change_brl')
    coverage_note = ('Calendar source coverage was confirmed.' if scope['coverage_confirmed']
                     else 'Source coverage has not been independently confirmed.')

    lines = [
        '# Olist exploratory analysis', '',
        f"Purchase window: **{scope['start'][:10]} to {scope['exclusive_end'][:10]}**, end excluded. "
        f"Customer snapshot: **{scope['rfm_exclusive_snapshot'][:10]}**, excluded.", '',
        f"The analysis covers **{commercial['item_count']:,} eligible items** and **{format_money(commercial['merchandise_brl'])} in recorded merchandise**. "
        f"There are {commercial['observed_months']} observed commercial months and {commercial['verified_months']} verified comparable months. "
        f'{coverage_note}', '',
        '## Commercial change', '',
        f"Recorded merchandise changed by **{format_money(bridge['observed_change_brl'])}** from {baseline['month']} to {recent['month']}. "
        f"The item-count component was {format_money(bridge['item_count_term_brl'])}; the average-item-value component was {format_money(bridge['average_item_value_term_brl'])}. "
        'The calculation changes item count first and allocates the interaction to average item value. A change in average item value can reflect product mix.', '',
    ]
    if not top_gains.empty:
        lines.extend(['Largest recorded category increases in the comparison:', ''])
        for row in top_gains.itertuples(index=False):
            lines.append(f'- {row.reporting_category}: {format_money(row.merchandise_change_brl)}')
        lines.append('')
    seller = commercial['sellers']
    if seller['sellers_to_80_pct'] is not None:
        lines.extend([
            f"**{seller['sellers_to_80_pct']:,} of {seller['seller_count']:,} sellers** reached 80% of recorded merchandise. "
            f"The top 20% of sellers contributed {format_number(seller['top_20_pct_share_pct'], suffix='%')}. "
            'This measures observed contribution; it does not measure profitability or seller risk on its own.', '',
        ])
    lines.extend([
        '## Fulfillment and customer reviews', '',
        '| Purchase month | Recorded merchandise | Late / eligible deliveries | Late rate | P90 duration |',
        '| --- | ---: | ---: | ---: | ---: |',
    ])
    for row in (baseline, recent, reference):
        lines.append(f"| {row['month']} | {format_money(row['recorded_merchandise_brl'])} | {row['late_orders']:,} / "
                     f"{row['punctuality_eligible_orders']:,} | {format_number(row['late_rate_pct'], suffix='%')} | "
                     f"{format_number(row['p90_delivery_days'], suffix=' days')} |")
    if summary['observed_late_rate_change_pp'] is not None:
        lines.extend(['', f"The all-state observed late-rate change was **{summary['observed_late_rate_change_pp']:+.2f} percentage points**, calculated from the unrounded rates."])
    if is_higher_late_rate_at_lower_value(reference, recent):
        lines.append('The reference month had a higher late rate at lower recorded merchandise than the comparison month. Investigate fulfillment by state, seller group, and handoff before assigning a cause.')
    lines.extend([
        '', f"Across the full window, {delivery['late_orders']:,} of {delivery['punctuality_eligible_orders']:,} eligible deliveries were late "
        f"({format_number(delivery['late_rate_pct'], suffix='%')}). Of {delivery['delivered_orders']:,} delivered orders, "
        f"{delivery['usable_durations']:,} had usable durations and {delivery['reviewed_orders']:,} had usable reviews. "
        f"The intersection contains **{delivery['paired_duration_review_orders']:,} orders**; Pearson r is "
        f"{format_number(delivery['duration_review_pearson'], 4)} and Spearman rho is {format_number(delivery['duration_review_spearman'], 4)}. "
        'These are descriptive associations among orders with both measurements.', '',
        '## Customer-state sensitivity', '',
    ])
    if mix['supported_states']:
        lines.extend([
            f"The primary comparison retains **{mix['supported_states']} known states** with at least {mix['min_comparisons']} eligible deliveries in each month. "
            f"This covers {format_number(mix['baseline_coverage_pct'], suffix='%')} of baseline and "
            f"{format_number(mix['comparison_coverage_pct'], suffix='%')} of comparison eligibility, including unknown states in the coverage denominators.", '',
            f"In those states the observed change was **{mix['supported_observed_change_pp']:+.2f} pp**. Holding state shares at baseline weights gives "
            f"**{mix['within_state_change_pp']:+.2f} pp**; the state-mix component is **{mix['mix_change_pp']:+.2f} pp**. "
            f"The standardized comparison late rate is {format_number(mix['comparison_at_baseline_mix_pct'], suffix='%')}. "
            'The decomposition applies to the same supported states in both periods. Displayed components are rounded independently. The comparison adjusts for customer state; seller mix, changes within states, estimated-date policy, and other factors remain unadjusted.', '',
        ])
        state_detail = report['tables']['state_mix']
        contributors = state_detail.loc[state_detail['within_state_contribution_pp'].gt(0)].nlargest(2, 'within_state_contribution_pp')
        if not contributors.empty:
            details = ', '.join(f'{row.customer_state} ({row.within_state_contribution_pp:+.2f} pp)'
                                for row in contributors.itertuples(index=False))
            lines.extend([f'Largest positive contributions to the within-state change at baseline weights: {details}.', ''])
    else:
        lines.extend(['No known states meet the minimum eligible count in both periods. A fixed-mix comparison is unavailable.', ''])
    lines.extend([
        '| Minimum eligible orders per state per month | States retained | Baseline coverage | Comparison coverage | Change at baseline state mix |',
        '| ---: | ---: | ---: | ---: | ---: |',
    ])
    for row in report['tables']['state_mix_sensitivity'].itertuples(index=False):
        lines.append(f'| {row.min_comparisons:,} | {row.supported_states:,} | '
                     f"{format_number(finite_or_none(row.baseline_coverage_pct), suffix='%')} | "
                     f"{format_number(finite_or_none(row.comparison_coverage_pct), suffix='%')} | "
                     f"{format_number(finite_or_none(row.within_state_change_pp), suffix=' pp')} |")
    lines.extend([
        '', 'Read the estimated change alongside the retained coverage at each threshold.', '',
        '## Customer behavior', '',
        f"**{customers['repeat_customers']:,} of {customers['eligible_customers']:,} eligible customers** made at least two observed purchases "
        f"({format_number(customers['observed_repeat_rate_pct'], suffix='%')}). "
        'The denominator is customers with a known identity and an eligible delivered purchase before the snapshot. Longer follow-up is needed to estimate churn or lifetime value.', '',
        '## Decision and follow-up', '',
        'Compare handoff timing and estimated-date practices within the supported states. If the late rate increased, check whether the change is concentrated in particular seller groups or kinds of orders. Use recorded merchandise and freight as observed measures; a profitability assessment requires external cost and fee inputs.', '',
        '## Supporting files', '',
    ])
    lines.extend(f'- [{filename}]({filename})' for filename in [*FILE_NAMES.values(), 'summary.json'])
    return '\n'.join([*lines, ''])


def is_higher_late_rate_at_lower_value(reference: dict, comparison: dict) -> bool:
    keys = ('late_rate_pct', 'recorded_merchandise_brl')
    if any(row[key] is None for row in (reference, comparison) for key in keys):
        return False
    return (reference['late_rate_pct'] > comparison['late_rate_pct']
            and reference['recorded_merchandise_brl'] < comparison['recorded_merchandise_brl'])


def export_eda_report(report: dict, output_dir: Path | str) -> None:
    """Prepare the full packet before replacing files in the output directory."""
    path = Path(output_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent, prefix='.eda-report-') as temporary:
        stage = Path(temporary)
        for key, filename in FILE_NAMES.items():
            report['tables'][key].to_csv(stage / filename, index=False)
        (stage / 'summary.json').write_text(json.dumps(report['summary'], ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        (stage / 'findings.md').write_text(render_findings(report), encoding='utf-8')
        path.mkdir(parents=True, exist_ok=True)
        for filename in [*FILE_NAMES.values(), 'summary.json', 'findings.md']:
            (stage / filename).replace(path / filename)
