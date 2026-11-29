"""reproducible charts using the validated Lesson 3.8/3.9 outputs.

Save beside statistical_performance_analyzer.py and temporal_performance_analyzer.py.
Run --test for checks, --demo for synthetic figures, or use the default focused
Olist window [2017-01-01, 2018-09-01). No raw data is needed for --test or --demo.
"""
from __future__ import annotations

import argparse
import json
from math import isclose
from pathlib import Path
import tempfile
from textwrap import fill
import unittest

import matplotlib
matplotlib.use('Agg')  # Choose the file-only backend before importing pyplot.
import matplotlib.pyplot as plt
from matplotlib.dates import AutoDateLocator, ConciseDateFormatter
from matplotlib.ticker import FuncFormatter, MaxNLocator, PercentFormatter
import numpy as np
import pandas as pd
import seaborn as sns

from statistical_performance_analyzer import build_statistical_analysis, build_test_inputs


FOCUSED_START = '2017-01-01'
FOCUSED_END = '2018-09-01'
PRICE_EDGES = (0, 25, 50, 75, 100, 125, 150, 175)
PUNCTUALITY = ('On time', 'Late', 'Unknown')
DISPLAY_MONEY_TOLERANCE = 0.01


def make_demo_monthly() -> pd.DataFrame:
    """A separate dated fixture. The exact eight Lesson 3.9 items have no dates."""
    return pd.DataFrame({
        'period': pd.period_range('2018-01', periods=3, freq='M'),
        'merchandise_value': [100.0, 0.0, 150.0],
        'has_dated_items': [True, False, True],
        'window_coverage_confirmed': [False] * 3,
        'verified_comparable': [False] * 3,
        'observed_mom_growth_pct': [np.nan] * 3,
        'mom_growth_pct': [np.nan] * 3,
    })


def production_monthly(inputs: dict) -> pd.DataFrame:
    """Reuse the Lesson 3.8 monthly helpers on already validated, dated frames."""
    from temporal_performance_analyzer import add_growth_metrics, aggregate_temporal_performance

    config = inputs['observation_config']
    # The Lesson 3.9 loader's selection does not establish independent coverage.
    coverage_confirmed = bool(config['coverage_confirmed'])
    monthly = aggregate_temporal_performance(
        inputs['items'], inputs['orders'], 'monthly', config['start'], config['exclusive_end'],
        coverage_confirmed=coverage_confirmed,
    )
    if config.get('undated_item_count', 0):
        monthly = monthly.assign(purchase_attribution_complete=False, verified_comparable=False)

    dates = inputs['items']['purchase_timestamp']
    inside = dates.ge(pd.Timestamp(config['start'])) & dates.lt(pd.Timestamp(config['exclusive_end']))
    dated_amount = float(inputs['items'].loc[inside, 'price'].sum())
    if not isclose(monthly['merchandise_value'].sum(), dated_amount,
                   rel_tol=0, abs_tol=DISPLAY_MONEY_TOLERANCE):
        raise ValueError('Monthly merchandise does not reconcile to dated eligible items')
    return add_growth_metrics(monthly)


def prepare_monthly(monthly: pd.DataFrame) -> pd.DataFrame:
    """Use NaN for unobserved values so Matplotlib leaves a real calendar gap."""
    result = monthly.copy()
    if isinstance(result['period'].dtype, pd.PeriodDtype):
        result['period'] = result['period'].dt.to_timestamp()
    else:
        result['period'] = pd.to_datetime(result['period'], errors='raise')
    result = result.sort_values('period').reset_index(drop=True)
    if len(result):
        months = pd.PeriodIndex(result['period'].dt.to_period('M'))
        if months.hasnans or not months.equals(pd.period_range(months[0], months[-1], freq='M')):
            raise ValueError('Monthly input must retain every calendar month with exactly one row per month')

    known = result['has_dated_items'].fillna(False) | result['window_coverage_confirmed'].fillna(False)
    verified = result['verified_comparable'].fillna(False)
    amount = result['merchandise_value'].astype(float).where(known)
    positive_prior = amount.shift().gt(0)
    adjacent_observed = known & known.shift(fill_value=False) & positive_prior
    adjacent_verified = adjacent_observed & verified & verified.shift(fill_value=False)
    result['merchandise_value'] = amount
    result['observed_mom_growth_pct'] = result['observed_mom_growth_pct'].astype(float).where(adjacent_observed)
    result['mom_growth_pct'] = result['mom_growth_pct'].astype(float).where(adjacent_verified)
    return result


def build_histogram(prices: pd.Series, edges=None) -> pd.DataFrame:
    """Calculate the chart bins once and keep the exact counts for reconciliation."""
    values = prices.dropna().to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError('Histogram expects finite nonnegative eligible prices')
    if edges is None:
        if not len(values):
            edges = [0, 1]
        elif values.min() == values.max():
            edges = [max(0, values.min() - 0.5), values.max() + 0.5]
        else:
            # Common-width bins include the whole range, including its observed tail.
            edges = np.linspace(0, values.max(), 41)
    edges = np.asarray(edges, dtype=float)
    if len(edges) < 2 or not np.isfinite(edges).all() or not (np.diff(edges) > 0).all():
        raise ValueError('Histogram edges must be finite and strictly increasing')

    counts, _ = np.histogram(values, bins=edges)
    if counts.sum() != len(values):
        raise ValueError('Histogram edges exclude some eligible observations')
    return pd.DataFrame({
        'bin_left': edges[:-1], 'bin_right': edges[1:], 'count': counts,
        'mean': float(values.mean()) if len(values) else np.nan,
        'median': float(np.median(values)) if len(values) else np.nan,
    })


def delivery_group_coverage(delivered: pd.DataFrame) -> pd.DataFrame:
    """Keep the source count separate from usable durations for each group."""
    return (
        delivered.groupby('punctuality_group', observed=True, sort=False)['delivery_days']
        .agg(delivered_orders='size', usable_durations='count', median_days='median')
        .reindex(PUNCTUALITY)
        .astype({'delivered_orders': 'Int64', 'usable_durations': 'Int64'})
        .fillna({'delivered_orders': 0, 'usable_durations': 0})
        .rename_axis('punctuality_group')
        .reset_index()
    )


def correlation_data(matrices: dict, method: str) -> pd.DataFrame:
    """Export each matrix cell alongside its original complete-pair denominator."""
    if method not in ('pearson', 'spearman'):
        raise ValueError('Use pearson or spearman for --method')
    coefficients, counts = matrices[method], matrices['pair_counts']
    if not coefficients.index.equals(coefficients.columns) or not counts.index.equals(coefficients.index) or not counts.columns.equals(coefficients.columns):
        raise ValueError('Coefficient and pair-count axes must align')
    return pd.DataFrame([
        {'x_variable': x, 'y_variable': y, 'coefficient': coefficients.loc[y, x],
         'pair_count': int(counts.loc[y, x])}
        for y in coefficients.index for x in coefficients.columns
    ], columns=['x_variable', 'y_variable', 'coefficient', 'pair_count'])


def build_pareto(sellers: pd.DataFrame) -> pd.DataFrame:
    ranked = sellers[['seller_id', 'merchandise_value']].sort_values(
        ['merchandise_value', 'seller_id'], ascending=[False, True], ignore_index=True,
    )
    if not ranked['seller_id'].is_unique:
        raise ValueError('Pareto input must have one row per seller')
    amounts = ranked['merchandise_value'].astype(float)
    if not np.isfinite(amounts.to_numpy()).all() or amounts.lt(0).any():
        raise ValueError('Pareto requires finite nonnegative merchandise')
    total = float(amounts.sum())
    ranked['rank'] = np.arange(1, len(ranked) + 1)
    ranked['cumulative_share_pct'] = amounts.cumsum() / total * 100 if total > 0 else np.nan
    return ranked


def finite_or_none(value):
    """Convert an unavailable pandas/NumPy number to standards-compliant JSON null."""
    return float(value) if pd.notna(value) and np.isfinite(value) else None


def build_visualization_report(results: dict, monthly: pd.DataFrame, *, mode: str, method: str = 'pearson') -> dict:
    """Build chart-ready tables from validated statistics and check their grain."""
    if mode not in ('synthetic', 'olist'):
        raise ValueError('Choose synthetic or olist mode')
    if not results['reconciliation']['all_passed']:
        raise ValueError('Charting requires successful Lesson 3.9 reconciliation')

    item = results['items']
    prices = item['data']['price']
    categories = item['categories'][['reporting_category', 'merchandise_value']].copy()
    categories = categories.sort_values(['merchandise_value', 'reporting_category'], ascending=[False, True])
    if not isclose(float(categories['merchandise_value'].sum()), float(prices.sum()),
                   rel_tol=0, abs_tol=DISPLAY_MONEY_TOLERANCE):
        raise ValueError('Category bars must reconcile to item merchandise')

    delivery = results['delivery']['data'][['order_id', 'punctuality_group', 'delivery_days', 'average_review_score']].copy()
    if delivery['order_id'].isna().any() or not delivery['order_id'].is_unique:
        raise ValueError('Delivery data must have one row per delivered order')
    coverage = delivery_group_coverage(delivery)
    if coverage['delivered_orders'].sum() != len(delivery):
        raise ValueError('Punctuality groups do not account for every delivered order')
    scatter = delivery[['delivery_days', 'average_review_score']].dropna().copy()
    matrices = results['delivery']['matrices']
    duration_review_count = int(matrices['pair_counts'].loc['delivery_days', 'average_review_score'])
    if len(scatter) != duration_review_count:
        raise ValueError('Scatter pair count differs from the correlation denominator')

    rfm = results['rfm']['data'][['frequency', 'monetary_value', 'log_monetary']].copy()
    if not np.allclose(np.log1p(rfm['monetary_value']), rfm['log_monetary'], equal_nan=True):
        raise ValueError('RFM log chart is inconsistent with the complete monetary population')

    charts = {
        'monthly': prepare_monthly(monthly), 'categories': categories,
        'histogram': build_histogram(prices, PRICE_EDGES if mode == 'synthetic' else None),
        'delivery': delivery, 'scatter': scatter, 'heatmap': correlation_data(matrices, method),
        'pareto': build_pareto(results['sellers']['summary']), 'rfm': rfm,
    }
    ranked = charts['pareto']
    reached = ranked.loc[ranked['cumulative_share_pct'].ge(80 - 1e-10)]
    crossing = int(reached.iloc[0]['rank']) if len(reached) else None
    observed_months = charts['monthly'].dropna(subset=['merchandise_value'])
    peak = observed_months.loc[observed_months['merchandise_value'].idxmax()] if len(observed_months) else None
    summary = {
        'mode': mode, 'correlation_method': method,
        'observation_config': results.get('observation_config', {}),
        'item_count': int(len(prices)), 'merchandise_brl': float(prices.sum()),
        'price_mean_brl': finite_or_none(prices.mean()), 'price_median_brl': finite_or_none(prices.median()),
        'category_count': int(len(categories)),
        'top_category': str(categories.iloc[0]['reporting_category']) if len(categories) else None,
        'top_category_merchandise_brl': float(categories.iloc[0]['merchandise_value']) if len(categories) else None,
        'calendar_months': int(len(charts['monthly'])), 'observed_months': int(len(observed_months)),
        'verified_months': int(charts['monthly']['verified_comparable'].fillna(False).sum()),
        'peak_month': peak['period'].strftime('%Y-%m') if peak is not None else None,
        'peak_month_merchandise_brl': finite_or_none(peak['merchandise_value']) if peak is not None else None,
        'delivered_orders': len(delivery), 'usable_durations': int(delivery['delivery_days'].count()),
        'median_delivery_days': finite_or_none(delivery['delivery_days'].median()),
        'p95_delivery_days': finite_or_none(delivery['delivery_days'].quantile(0.95)) if delivery['delivery_days'].count() else None,
        'complete_scatter_pairs': duration_review_count,
        'duration_review_pearson': finite_or_none(matrices['pearson'].loc['delivery_days', 'average_review_score']),
        'duration_review_spearman': finite_or_none(matrices['spearman'].loc['delivery_days', 'average_review_score']),
        'seller_count': len(ranked), 'sellers_to_80_pct': crossing,
        'share_at_80_pct_crossing': float(reached.iloc[0]['cumulative_share_pct']) if len(reached) else None,
        'top_20_pct_seller_share': finite_or_none(ranked['cumulative_share_pct'].iloc[int(np.ceil(len(ranked) * .2)) - 1]) if len(ranked) else None,
        'rfm_customers': len(rfm), 'complete_monetary_customers': int(rfm['monetary_value'].count()),
        'one_purchase_customers': int(rfm['frequency'].eq(1).sum()),
        'repeat_customers': int(rfm['frequency'].ge(2).sum()),
    }
    return {'charts': charts, 'delivery_coverage': coverage, 'summary': summary}


CHART_FILES = {
    'monthly': '01_monthly_merchandise.png',
    'categories': '02_category_merchandise.png',
    'histogram': '03_item_price_histogram.png',
    'delivery': '04_delivery_by_punctuality.png',
    'scatter': '05_duration_review.png',
    'heatmap': '06_order_correlation.png',
    'pareto': '07_seller_pareto.png',
    'rfm': '08_rfm_features.png',
}


def chart_index(summary: dict, coverage: pd.DataFrame) -> str:
    """Generate a reviewable index with analytical units and denominators."""
    mode = 'Synthetic teaching fixtures' if summary['mode'] == 'synthetic' else 'Olist source data'
    config = summary['observation_config']
    boundary = (f"Purchase dates: {config['start'][:10]} to {config['exclusive_end'][:10]} (end excluded). "
                f"RFM uses purchases before {config['rfm_exclusive_snapshot'][:10]}."
                if 'start' in config else 'The three-month calendar fixture is separate from the undated item fixture.')
    captions = {
        'monthly': 'Month grain. Recorded merchandise (BRL) and month-over-month growth (%). Gaps indicate unavailable observations or comparisons.',
        'categories': 'Category grain. Recorded merchandise (BRL) for every category, including the unknown group when present.',
        'histogram': 'Item grain. Recorded price (BRL) versus count. Bin edges and exact counts appear in the CSV.',
        'delivery': 'Delivered order grain. Duration in days. Group labels include the number of usable durations and delivered orders.',
        'scatter': f"Order grain. Duration in days and order-average review. {summary['complete_scatter_pairs']:,} complete pairs. Dense displays aggregate marks into bins without dropping pairs.",
        'heatmap': f"Order grain. {summary['correlation_method'].title()} coefficient from −1 to +1, with complete-pair counts. Gray cells are unavailable.",
        'pareto': 'Seller grain. Cumulative percent of recorded merchandise, after sorting sellers by value. Amounts are not measured profit.',
        'rfm': 'Customer grain. Complete monetary feature in BRL, log1p feature, and discrete observed purchase counts. A one-purchase history does not establish churn.',
    }
    lines = ['# Lesson 3.10 visualization report', '', mode, '', boundary, '']
    if summary['mode'] == 'olist' and not config.get('coverage_confirmed', False):
        lines.extend(['Calendar source coverage was unconfirmed. Observed growth is provisional.', ''])
    for key, filename in CHART_FILES.items():
        title = filename[3:-4].replace('_', ' ').capitalize()
        lines.append(f'- [{title}]({filename}). {captions[key]}')
    lines.extend(['', '## Delivery coverage', '', '| Group | Usable durations | Delivered orders |', '|---|---:|---:|'])
    for row in coverage.itertuples(index=False):
        lines.append(f'| {row.punctuality_group} | {row.usable_durations:,} | {row.delivered_orders:,} |')
    lines.extend(['', 'The correlation describes an association in complete pairs. Delivery outcomes and causes require additional evidence.', ''])
    return '\n'.join(lines)


def export_visualization_report(report: dict, output_dir: Path | str) -> None:
    """Draw all figures first, then publish the checked report files together."""
    output = Path(output_dir)
    output.parent.mkdir(parents=True, exist_ok=True)
    charts, summary = report['charts'], report['summary']
    drawers = {
        'monthly': draw_monthly, 'categories': draw_categories, 'histogram': draw_histogram,
        'delivery': draw_delivery, 'scatter': draw_scatter, 'heatmap': draw_heatmap,
        'pareto': draw_pareto, 'rfm': draw_rfm,
    }
    sns.set_theme(style='whitegrid', context='notebook')
    with tempfile.TemporaryDirectory(dir=output.parent, prefix='.visual-report-') as staging:
        stage = Path(staging)
        for key, draw in drawers.items():
            figure = draw(charts[key])
            try:
                if key == 'heatmap':
                    method = summary['correlation_method'].title()
                    figure.axes[0].set_title(f'{method} correlations and complete pairs', loc='left', fontweight='bold')
                source = 'Synthetic fixture' if summary['mode'] == 'synthetic' else 'Olist observed data'
                start = summary['observation_config'].get('start')
                end = summary['observation_config'].get('exclusive_end')
                if start and end:
                    source += f' | {start[:10]} to {end[:10]} (end excluded)'
                figure.suptitle(source, fontsize=10, color='#334155')
                image = stage / CHART_FILES[key]
                figure.savefig(image, dpi=150, facecolor='white')
                if image.stat().st_size == 0:
                    raise OSError(f'Empty chart file: {image.name}')
            finally:
                plt.close(figure)
        table_exports = {'monthly': 'monthly_chart_data.csv', 'categories': 'category_chart_data.csv',
                         'histogram': 'price_histogram_bins.csv', 'heatmap': 'order_correlation_cells.csv'}
        for key, filename in table_exports.items():
            charts[key].to_csv(stage / filename, index=False)
        report['delivery_coverage'].to_csv(stage / 'delivery_group_coverage.csv', index=False)
        charts['pareto'].drop(columns='seller_id').to_csv(stage / 'seller_pareto_data.csv', index=False)
        (stage / 'chart_summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
        (stage / 'chart_index.md').write_text(chart_index(summary, report['delivery_coverage']), encoding='utf-8')
        output.mkdir(parents=True, exist_ok=True)
        for path in sorted(stage.iterdir()):
            path.replace(output / path.name)


def run_demo(*, method='pearson') -> dict:
    results = build_statistical_analysis(build_test_inputs())
    return build_visualization_report(results, make_demo_monthly(), mode='synthetic', method=method)


def run_olist(start: str, end: str, snapshot: str, *, method='pearson') -> dict:
    from statistical_performance_analyzer import load_statistical_inputs

    inputs = load_statistical_inputs(start, end, snapshot)
    results = build_statistical_analysis(inputs)
    return build_visualization_report(results, production_monthly(inputs), mode='olist', method=method)


CHART_BLUE = '#176b87'
CHART_AMBER = '#ad541f'
CHART_INK = '#263750'


def _new_chart(title, *, figsize=(8.4, 4.8)):
    fig, ax = plt.subplots(figsize=figsize, layout='constrained')
    ax.set_title(title, loc='left', fontweight='bold')
    return fig, ax


def _show_empty(ax, message='No usable observations'):
    ax.text(.5, .5, message, ha='center', va='center', transform=ax.transAxes, color=CHART_INK)


def _format_currency(value, _position):
    return f'{value:,.0f}'


def _format_correlation_label(name):
    aliases = {
        'average_review_score': 'Average review score',
        'delivery_days': 'Delivery days',
        'delivery_variance_days': 'Signed delivery variance',
        'item_merchandise_subtotal': 'Order merchandise subtotal',
    }
    return fill(aliases.get(name, name.replace('_', ' ').capitalize()), width=19)


def draw_monthly(frame):
    """Plot observed merchandise and both growth definitions on a common calendar."""
    fig, (level, growth) = plt.subplots(2, 1, figsize=(9.1, 6.1), sharex=True, layout='constrained')
    level.set_title('Recorded merchandise by purchase month', loc='left', fontweight='bold')
    growth.set_title('Month-over-month growth', loc='left', fontweight='bold')
    dates = frame['period']
    amounts = frame['merchandise_value']
    if amounts.notna().any():
        level.plot(dates, amounts, color=CHART_BLUE, marker='o', markersize=4)
    else:
        _show_empty(level, 'No monthly values available')
    growth.axhline(0, color='#a2aeb5', linewidth=.8, zorder=0)
    for column, color, marker, style, name in [
        ('observed_mom_growth_pct', CHART_AMBER, 'o', '--', 'Provisional observed growth'),
        ('mom_growth_pct', CHART_BLUE, 's', '-', 'Verified comparable growth'),
    ]:
        if column in frame and frame[column].notna().any():
            growth.plot(dates, frame[column], color=color, marker=marker, markersize=4, linestyle=style, label=name)
    if growth.get_legend_handles_labels()[0]:
        growth.legend(loc='best')
    else:
        _show_empty(growth, 'No eligible month-over-month comparisons')
    if not frame.empty:
        expected_span = dates.max() - dates.min()
        padding = max(pd.Timedelta(days=3), expected_span * .035)
        growth.set_xlim(dates.min() - padding, dates.max() + padding)
        locator = AutoDateLocator(minticks=3, maxticks=9)
        growth.xaxis.set_major_locator(locator)
        growth.xaxis.set_major_formatter(ConciseDateFormatter(locator))
    level.set_ylabel('Recorded merchandise (BRL)')
    level.yaxis.set_major_formatter(FuncFormatter(_format_currency))
    growth.set(xlabel='Purchase month', ylabel='Month-over-month change')
    growth.yaxis.set_major_formatter(PercentFormatter(100))
    return fig


def draw_categories(frame):
    """Plot every reporting category and keep the zero baseline."""
    ordered = frame.sort_values(['merchandise_value', 'reporting_category'], ascending=[True, False])
    height = max(4.3, .27 * len(ordered) + 1.55)
    fig, ax = _new_chart('Recorded merchandise by product category', figsize=(9.4, height))
    if ordered.empty:
        _show_empty(ax, 'No eligible item categories')
    else:
        colors = [CHART_AMBER if name == 'Unknown category' else CHART_BLUE
                  for name in ordered['reporting_category']]
        labels = [name.replace('_', ' ') for name in ordered['reporting_category'].astype(str)]
        bars = ax.barh(np.arange(len(labels)), ordered['merchandise_value'], color=colors)
        ax.set_yticks(np.arange(len(labels)), labels=labels, fontsize=8 if len(labels) > 25 else 10)
        if len(labels) <= 15:
            ax.bar_label(bars, labels=[f'{v:,.2f}' for v in ordered['merchandise_value']], padding=3, fontsize=9)
        best = ordered['merchandise_value'].max()
        ax.set_xlim(0, max(float(best) * (1.2 if len(labels) <= 15 else 1.06), 1))
    ax.set_xlabel('Recorded merchandise (BRL)')
    ax.xaxis.set_major_formatter(FuncFormatter(_format_currency))
    return fig


def draw_histogram(frame):
    """Draw audited precomputed bins. Unequal-width input uses density."""
    fig, ax = _new_chart('Distribution of recorded item prices')
    usable_count = int(frame['count'].sum())
    if not usable_count:
        _show_empty(ax, 'No usable item prices')
        ax.set(xlabel='Recorded item price (BRL)', ylabel='Items')
        return fig
    widths = (frame['bin_right'] - frame['bin_left']).to_numpy(dtype=float)
    equal_width = np.allclose(widths, widths[0])
    heights = frame['count'] if equal_width else frame['count'] / widths
    ax.bar(frame['bin_left'], heights, width=widths, align='edge', color=CHART_BLUE, edgecolor='white')
    for column, color, style, name in [('median', CHART_INK, '--', 'Median'), ('mean', CHART_AMBER, ':', 'Mean')]:
        value = frame[column].iloc[0]
        if pd.notna(value):
            ax.axvline(value, color=color, linestyle=style, linewidth=2, label=f'{name} R${value:,.2f}')
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc='best')
    ax.set(xlabel=f'Recorded item price (BRL) · {usable_count:,} usable items',
           ylabel='Items' if equal_width else 'Items per BRL')
    if equal_width:
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    return fig


def draw_delivery(frame):
    """Label valid/all counts by punctuality, including groups with zero usability."""
    fig, ax = _new_chart('Delivery duration by punctuality')
    if frame.empty:
        _show_empty(ax, 'No delivered orders')
        ax.set_ylabel('Purchase-to-delivery duration (days)')
        return fig
    groups = frame['punctuality_group'].astype('string').fillna('Unknown')
    other = sorted(set(groups) - set(PUNCTUALITY))
    labels = []
    usable_total = 0
    for position, group in enumerate([*PUNCTUALITY, *other], 1):
        duration = frame.loc[groups.eq(group), 'delivery_days']
        values = duration.dropna().to_numpy(dtype=float)
        usable_total += len(values)
        if len(values) >= 4:
            ax.boxplot(values, positions=[position], widths=.46, manage_ticks=False, whis=1.5,
                       patch_artist=True, boxprops={'facecolor': '#bfdae3', 'edgecolor': CHART_BLUE},
                       medianprops={'color': CHART_INK, 'linewidth': 1.6},
                       flierprops={'marker': 'o', 'markersize': 3, 'markeredgecolor': CHART_AMBER})
        elif len(values):
            offsets = np.linspace(-.12, .12, len(values)) if len(values) > 1 else np.array([0.])
            ax.scatter(position + offsets, values, color=CHART_BLUE, s=28)
        labels.append(f'{group}\n{len(values):,}/{len(duration):,} usable')
    ax.set_xticks(range(1, len(labels) + 1), labels=labels)
    ax.set_xlim(.5, len(labels) + .5)
    ax.set_ylabel('Purchase-to-delivery duration (days)')
    if not usable_total:
        _show_empty(ax, 'No usable delivery durations')
    return fig


def draw_scatter(frame):
    """Render all complete pairs individually or aggregate them into hexagons."""
    fig, ax = _new_chart('Delivery duration and order-average review')
    pairs = frame[['delivery_days', 'average_review_score']].dropna()
    x, y = pairs['delivery_days'], pairs['average_review_score']
    if pairs.empty:
        _show_empty(ax, 'No complete order pairs')
    elif len(pairs) > 2000 and x.nunique() > 1 and y.nunique() > 1:
        marks = ax.hexbin(x, y, mincnt=1, gridsize=(50, 30), bins='log', cmap='viridis')
        fig.colorbar(marks, ax=ax, label='Orders per hexagon (log colors)')
    else:
        ax.scatter(x, y, s=40 if len(pairs) < 100 else 14, alpha=.78 if len(pairs) < 100 else .28, color=CHART_BLUE)
    ax.set(xlabel=f'Purchase-to-delivery duration (days) · {len(pairs):,} complete order pairs',
           ylabel='Order-average review score', ylim=(.75, 5.25), yticks=[1, 2, 3, 4, 5])
    return fig


def draw_heatmap(frame):
    """Show coefficients and their support on a fixed diverging scale."""
    fig, ax = _new_chart('Order-level correlations and complete pairs', figsize=(7.8, 6.7))
    if frame.empty:
        _show_empty(ax, 'No correlation matrix supplied')
        return fig
    rows = frame['y_variable'].drop_duplicates().tolist()
    columns = frame['x_variable'].drop_duplicates().tolist()
    numeric = frame.assign(coefficient=pd.to_numeric(frame['coefficient'], errors='raise').astype('Float64'))
    coefs = numeric.pivot(index='y_variable', columns='x_variable', values='coefficient').reindex(index=rows, columns=columns).astype(float)
    counts = frame.pivot(index='y_variable', columns='x_variable', values='pair_count').reindex_like(coefs)
    labels = pd.DataFrame('', index=coefs.index, columns=coefs.columns)
    for row in rows:
        for col in columns:
            value = coefs.loc[row, col]
            count = counts.loc[row, col]
            if pd.notna(value):
                labels.loc[row, col] = f'{value:+.2f}\nn={count:,}' if pd.notna(count) else f'{value:+.2f}'
    x_labels = [_format_correlation_label(name) for name in columns]
    y_labels = [_format_correlation_label(name) for name in rows]
    ax.set_facecolor('#e9edf1')
    sns.heatmap(coefs, mask=coefs.isna(), vmin=-1, vmax=1, cmap='vlag', annot=labels, fmt='',
                xticklabels=x_labels, yticklabels=y_labels, cbar_kws={'label': 'Correlation coefficient'},
                linewidths=.7, linecolor='white', square=len(rows) == len(columns), ax=ax)
    for i, row in enumerate(rows):
        for j, col in enumerate(columns):
            if pd.isna(coefs.loc[row, col]):
                count = counts.loc[row, col]
                label = f'NA\nn={count:,}' if pd.notna(count) else 'NA'
                ax.text(j + .5, i + .5, label, ha='center', va='center', color=CHART_INK, fontsize=8)
    ax.set(xlabel='Gray cells are unavailable', ylabel='')
    ax.tick_params(axis='both', labelrotation=0, labelsize=8)
    return fig


def draw_pareto(frame):
    """Plot the cumulative seller merchandise share and its first 80% crossing."""
    fig, ax = _new_chart('Cumulative merchandise share by seller rank')
    ranked = frame.sort_values('rank')
    usable = ranked.loc[ranked['cumulative_share_pct'].notna()]
    if usable.empty:
        _show_empty(ax, 'Cumulative share is unavailable without positive merchandise')
    else:
        ranks = usable['rank'].to_numpy(dtype=float)
        shares = usable['cumulative_share_pct'].to_numpy(dtype=float)
        ax.plot(np.r_[0, ranks], np.r_[0, shares], color=CHART_BLUE,
                marker='o' if len(usable) <= 25 else None, linewidth=2)
        ax.axhline(80, color=CHART_AMBER, linestyle='--', linewidth=1.3, label='80% threshold')
        crossing = usable.loc[usable['cumulative_share_pct'].ge(80)].head(1)
        if not crossing.empty:
            rank = int(crossing['rank'].iloc[0])
            share = float(crossing['cumulative_share_pct'].iloc[0])
            ax.scatter(rank, share, color=CHART_AMBER, marker='D', zorder=4,
                       label=f'First crossing: {rank:,} sellers ({share:.2f}%)')
        ax.legend(loc='lower right')
    ax.set(xlabel='Seller rank by recorded merchandise', ylabel='Cumulative share', ylim=(0, 105))
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.yaxis.set_major_formatter(PercentFormatter(100))
    return fig


def draw_rfm(frame):
    """Plot matched complete monetary samples and discrete purchase frequencies."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), layout='constrained')
    money = frame[['monetary_value', 'log_monetary']].dropna()
    for ax, (field, label, title) in zip(axes[:2], [
        ('monetary_value', 'Complete observed merchandise (BRL)', 'Original monetary feature'),
        ('log_monetary', 'Natural log of (1 + monetary value)', 'Transformed monetary feature'),
    ]):
        if money.empty:
            _show_empty(ax, 'No complete monetary values')
        else:
            bins = min(30, max(1, int(np.ceil(np.sqrt(len(money))))))
            ax.hist(money[field].to_numpy(dtype=float), bins=bins, color=CHART_BLUE, edgecolor='white')
        ax.set(title=title, xlabel=label, ylabel=f'Customers (n={len(money):,})')
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))

    frequency = frame['frequency'].dropna().value_counts().sort_index()
    ax = axes[2]
    if frequency.empty:
        _show_empty(ax, 'No usable purchase frequencies')
    else:
        ax.bar(frequency.index.to_numpy(dtype=float), frequency.to_numpy(dtype=int), width=.72, color=CHART_BLUE)
    ax.set(title='Discrete purchase frequency', xlabel='Observed delivered purchases',
           ylabel=f'Customers (n={frequency.sum():,})')
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    return fig




class VisualizationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = run_demo()

    def test_01_monthly_gap(self):
        frame = self.report['charts']['monthly']
        self.assertEqual(frame['period'].dt.strftime('%Y-%m').tolist(), ['2018-01', '2018-02', '2018-03'])
        self.assertEqual(frame['merchandise_value'].dropna().tolist(), [100, 150])
        self.assertTrue(pd.isna(frame.loc[1, 'merchandise_value']))
        figure = draw_monthly(frame)
        try:
            self.assertTrue(np.isnan(figure.axes[0].lines[0].get_ydata()[1]))
        finally:
            plt.close(figure)

    def test_02_no_gap_bridging_or_invented_verified_growth(self):
        monthly = make_demo_monthly()
        monthly.loc[2, ['observed_mom_growth_pct', 'mom_growth_pct']] = 50
        prepared = prepare_monthly(monthly)
        self.assertTrue(prepared['observed_mom_growth_pct'].isna().all())
        self.assertTrue(prepared['mom_growth_pct'].isna().all())

    def test_03_confirmed_zero_is_a_value(self):
        monthly = make_demo_monthly()
        monthly.loc[1, 'window_coverage_confirmed'] = True
        self.assertEqual(prepare_monthly(monthly).loc[1, 'merchandise_value'], 0)

    def test_04_deleted_month_row_fails(self):
        with self.assertRaisesRegex(ValueError, 'every calendar month'):
            prepare_monthly(make_demo_monthly().drop(index=1))

    def test_05_category_total_and_retained_unknown(self):
        table = self.report['charts']['categories']
        self.assertEqual(table['reporting_category'].tolist(), ['electronics', 'books', 'Unknown category'])
        self.assertEqual(table['merchandise_value'].tolist(), [210, 110, 60])
        self.assertEqual(table['merchandise_value'].sum(), 380)

    def test_06_histogram_counts_and_boundary(self):
        table = self.report['charts']['histogram']
        self.assertEqual(table['count'].tolist(), [3, 2, 2, 0, 0, 0, 1])
        self.assertEqual(table['count'].sum(), 8)
        self.assertEqual(table.loc[0, 'median'], 35)
        self.assertEqual(table.loc[0, 'mean'], 47.5)
        self.assertEqual(build_histogram(pd.Series([25.0, 50.0]), [0, 25, 50])['count'].tolist(), [0, 2])

    def test_07_bad_or_truncating_histogram_edges_fail(self):
        for edges in ([0, 5, 5], [0, 5]):
            with self.subTest(edges=edges), self.assertRaises(ValueError):
                build_histogram(pd.Series([10.0]), edges)

    def test_08_delivery_counts_include_unknown(self):
        table = self.report['delivery_coverage'].set_index('punctuality_group')
        self.assertEqual(table['usable_durations'].tolist(), [2, 3, 0])
        self.assertEqual(table['delivered_orders'].tolist(), [2, 3, 1])
        self.assertEqual(table.loc['Late', 'median_days'], 5)
        self.assertTrue(pd.isna(table.loc['Unknown', 'median_days']))

    def test_09_scatter_and_heatmap_same_pairs(self):
        s = self.report['charts']['scatter']
        self.assertEqual(s['delivery_days'].tolist(), [2, 3, 4, 5, 20])
        self.assertEqual(s['average_review_score'].tolist(), [5, 4, 4, 3, 1])
        m = self.report['charts']['heatmap'].set_index(['x_variable', 'y_variable'])
        for coord in [('delivery_days', 'average_review_score'), ('average_review_score', 'delivery_days')]:
            self.assertEqual(m.loc[coord, 'pair_count'], len(s))
            self.assertAlmostEqual(m.loc[coord, 'coefficient'], -42.6 / np.sqrt(222.8 * 9.2))

    def test_10_spearman_selection(self):
        r = run_demo(method='spearman')
        cells = r['charts']['heatmap'].set_index(['x_variable', 'y_variable'])
        self.assertAlmostEqual(cells.loc[('delivery_days', 'average_review_score'), 'coefficient'], -0.9746794345)

    def test_11_pareto_threshold_and_zero_total(self):
        s = self.report['summary']
        self.assertEqual(s['sellers_to_80_pct'], 2)
        self.assertAlmostEqual(s['share_at_80_pct_crossing'], 310 / 380 * 100)
        self.assertAlmostEqual(self.report['charts']['pareto']['cumulative_share_pct'].iloc[-1], 100)
        zero = build_pareto(pd.DataFrame({'seller_id': ['a'], 'merchandise_value': [0]}))
        self.assertTrue(zero['cumulative_share_pct'].isna().all())

    def test_12_customer_feature_population(self):
        table = self.report['charts']['rfm']
        self.assertEqual(table['frequency'].value_counts().sort_index().to_dict(), {1: 2, 2: 2})
        self.assertEqual(table['monetary_value'].tolist(), [60, 60, 150, 50])
        np.testing.assert_allclose(table['log_monetary'], np.log1p([60, 60, 150, 50]))

    def test_13_failed_upstream_stops_charting(self):
        with self.assertRaisesRegex(ValueError, 'successful Lesson 3.9 reconciliation'):
            build_visualization_report({'reconciliation': {'all_passed': False}}, make_demo_monthly(), mode='synthetic')

    def test_14_export_eight_nonempty_figures(self):
        with tempfile.TemporaryDirectory() as root:
            output = Path(root) / 'charts'
            export_visualization_report(self.report, output)
            for filename in CHART_FILES.values():
                png = (output / filename).read_bytes()
                self.assertGreater(len(png), 2000)
                self.assertTrue(png.startswith(b'\x89PNG\r\n\x1a\n'))
            summary = json.loads((output / 'chart_summary.json').read_text(encoding='utf-8'))
            self.assertEqual(summary['complete_scatter_pairs'], 5)
            self.assertIn('04_delivery_by_punctuality.png', (output / 'chart_index.md').read_text(encoding='utf-8'))

    def test_15_empty_inputs_export_with_unavailable_measurements(self):
        inputs = build_test_inputs()
        for key, value in list(inputs.items()):
            if isinstance(value, pd.DataFrame):
                inputs[key] = value.iloc[:0].copy()
        report = build_visualization_report(build_statistical_analysis(inputs), make_demo_monthly().iloc[:0], mode='synthetic')
        self.assertIsNone(report['summary']['duration_review_pearson'])
        self.assertIsNone(report['summary']['sellers_to_80_pct'])
        self.assertEqual(report['summary']['usable_durations'], 0)
        with tempfile.TemporaryDirectory() as root:
            export_visualization_report(report, Path(root) / 'empty')

    def test_16_hexbin_keeps_every_pair(self):
        n = 2250
        pairs = pd.DataFrame({'delivery_days': np.arange(n) / 100, 'average_review_score': 1 + np.arange(n) % 5})
        figure = draw_scatter(pairs)
        try:
            self.assertEqual(int(figure.axes[0].collections[0].get_array().sum()), n)
        finally:
            plt.close(figure)


def run_visual_tests() -> None:
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(VisualizationTests))
    if not result.wasSuccessful():
        raise SystemExit(1)
    print(f'All {result.testsRun} visualization test groups passed.')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--test', action='store_true', help='Run deterministic chart checks')
    modes.add_argument('--demo', action='store_true', help='Draw the synthetic lesson fixtures')
    parser.add_argument('--start', default=FOCUSED_START, help='Included purchase-window date')
    parser.add_argument('--end', default=FOCUSED_END, help='Excluded purchase-window date')
    parser.add_argument('--snapshot', help='Exclusive RFM snapshot date, defaults to --end')
    parser.add_argument('--method', choices=('pearson', 'spearman'), default='pearson')
    parser.add_argument('--output-dir', type=Path, help='Where to save charts and chart data')
    args = parser.parse_args()
    if args.test:
        run_visual_tests()
        return
    is_demo = args.demo
    dest = args.output_dir or Path('lesson_3_10_charts') / ('synthetic' if is_demo else 'olist')
    report = run_demo(method=args.method) if is_demo else run_olist(args.start, args.end, args.snapshot or args.end, method=args.method)
    export_visualization_report(report, dest)
    print(f'Saved {len(CHART_FILES)} figures and verification tables to {dest.resolve()}')
    print(f"Start with {dest.resolve() / 'chart_index.md'}")


if __name__ == '__main__':
    main()
