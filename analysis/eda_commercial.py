"""Reconcile dated merchandise, category changes, and seller concentration."""

from __future__ import annotations

import math
import re

import numpy as np
import pandas as pd

from statistical_performance_analyzer import concentration_table


BRL_TOLERANCE = 0.01
UNKNOWN_CATEGORY = 'Unknown category'


def merchandise_bridge(prior_items, prior_brl, current_items, current_brl):
    """Decompose the merchandise change, assigning interaction to average value."""
    if prior_items <= 0 or current_items <= 0:
        raise ValueError('Both months must have positive eligible item counts')

    prior_average = prior_brl / prior_items
    current_average = current_brl / current_items
    item_count_term = (current_items - prior_items) * prior_average
    average_item_value_term = current_items * (current_average - prior_average)
    observed_change = current_brl - prior_brl
    if not math.isclose(item_count_term + average_item_value_term, observed_change,
                        rel_tol=0, abs_tol=BRL_TOLERANCE):
        raise ValueError('Merchandise bridge does not reconcile')

    return {
        'item_count_term_brl': round(float(item_count_term), 2),
        'average_item_value_term_brl': round(float(average_item_value_term), 2),
        'observed_change_brl': round(float(observed_change), 2),
    }


def _require_columns(frame, columns, name):
    missing = sorted(set(columns).difference(frame.columns))
    if missing:
        raise ValueError(f'{name} is missing columns: {", ".join(missing)}')


def _nonnegative_numeric(series, name, *, integral=False):
    values = pd.to_numeric(series, errors='raise')
    amounts = values.to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(amounts).all() or (amounts < 0).any():
        raise ValueError(f'{name} must contain finite nonnegative values')
    if integral:
        if (amounts % 1 != 0).any():
            raise ValueError(f'{name} must contain whole counts')
        return values.astype('int64')
    return values.astype('float64')


def _month_label(value):
    label = str(value)
    if not re.fullmatch(r'\d{4}-(0[1-9]|1[0-2])', label):
        raise ValueError('Comparison months must use YYYY-MM')
    return label


def _check_totals(expected, actual, name):
    if not np.array_equal(expected['item_count'].to_numpy(), actual['item_count'].to_numpy()):
        raise ValueError(f'{name} item counts do not reconcile')
    if not np.allclose(expected['merchandise_brl'].to_numpy(), actual['merchandise_brl'].to_numpy(),
                       rtol=0, atol=BRL_TOLERANCE):
        raise ValueError(f'{name} merchandise does not reconcile')


def _summarize_items(items, key):
    return items.groupby(key, observed=True, dropna=False).agg(
        item_count=('price', 'size'),
        merchandise_brl=('price', 'sum'),
    )


def analyze_commercial(items, monthly, seller_summary, baseline_month, comparison_month):
    """Compare months within the selected dated item population and return reconciled aggregates."""
    baseline_month, comparison_month = map(_month_label, (baseline_month, comparison_month))
    if baseline_month >= comparison_month:
        raise ValueError('The baseline month must precede the comparison month')

    item_columns = ('source_row_id', 'purchase_timestamp', 'price', 'reporting_category', 'seller_id')
    _require_columns(items, item_columns, 'Item source')
    _require_columns(monthly, ('period', 'item_count', 'merchandise_value', 'has_dated_items',
                               'verified_comparable'), 'Monthly summary')
    _require_columns(seller_summary, ('seller_id', 'item_count', 'merchandise_value'), 'Seller summary')
    if items['source_row_id'].isna().any() or not items['source_row_id'].is_unique:
        raise ValueError('Expected one row per eligible source item')

    source = items.loc[:, list(item_columns)].copy()
    source['price'] = _nonnegative_numeric(source['price'], 'Item price')
    purchases = pd.to_datetime(source['purchase_timestamp'], errors='raise')
    if purchases.isna().any() or purchases.dt.tz is not None:
        raise ValueError('Commercial analysis requires dated, timezone-naive purchases')
    source['purchase_month'] = purchases.dt.to_period('M').astype(str)
    categories = source['reporting_category'].astype('string').str.strip()
    source['reporting_category'] = categories.mask(categories.eq('')).fillna(UNKNOWN_CATEGORY)
    source['seller_id'] = source['seller_id'].astype('string')
    if source['seller_id'].isna().any() or source['seller_id'].str.strip().eq('').any():
        raise ValueError('Eligible items must have seller identifiers')

    calendar = monthly.copy()
    periods = pd.PeriodIndex(calendar['period'], freq='M')
    if periods.hasnans or not periods.is_unique:
        raise ValueError('Expected distinct calendar months in the monthly summary')
    calendar['purchase_month'] = periods.astype(str)
    calendar = calendar.sort_values('purchase_month', ignore_index=True)
    calendar['item_count'] = _nonnegative_numeric(calendar['item_count'], 'Monthly item count', integral=True)
    calendar['merchandise_value'] = _nonnegative_numeric(calendar['merchandise_value'], 'Monthly merchandise')
    reported_months = calendar.set_index('purchase_month').rename(columns={'merchandise_value': 'merchandise_brl'})
    source_months = _summarize_items(source, 'purchase_month')
    if not source_months.index.isin(reported_months.index).all():
        raise ValueError('Eligible items fall outside the reported month population')
    _check_totals(source_months.reindex(reported_months.index, fill_value=0), reported_months, 'Monthly')

    selected = reported_months.reindex([baseline_month, comparison_month])
    if not selected['item_count'].gt(0).all() or not selected['has_dated_items'].fillna(False).all():
        raise ValueError('Both comparison months must contain observed eligible items')
    if 'full_calendar_period' in selected and not selected['full_calendar_period'].fillna(False).all():
        raise ValueError('Both comparison months must be fully inside the purchase window')
    if not calendar['has_dated_items'].fillna(False).eq(calendar['item_count'].gt(0)).all():
        raise ValueError('Calendar observation flags do not reconcile to item counts')

    ranked_sellers = seller_summary.loc[:, ['seller_id', 'item_count', 'merchandise_value']].copy()
    ranked_sellers['seller_id'] = ranked_sellers['seller_id'].astype('string')
    if ranked_sellers['seller_id'].isna().any() or not ranked_sellers['seller_id'].is_unique:
        raise ValueError('Expected one row per seller in the seller summary')
    ranked_sellers['item_count'] = _nonnegative_numeric(ranked_sellers['item_count'], 'Seller item count', integral=True)
    ranked_sellers['merchandise_value'] = _nonnegative_numeric(ranked_sellers['merchandise_value'], 'Seller merchandise')
    source_sellers = _summarize_items(source, 'seller_id')
    reported_sellers = ranked_sellers.set_index('seller_id').rename(columns={'merchandise_value': 'merchandise_brl'})
    if set(source_sellers.index) != set(reported_sellers.index):
        raise ValueError('Reported sellers differ from the eligible item population')
    _check_totals(source_sellers, reported_sellers.reindex(source_sellers.index), 'Seller')

    category_summary = (_summarize_items(source, 'reporting_category').reset_index()
                        .sort_values(['merchandise_brl', 'reporting_category'], ascending=[False, True], ignore_index=True))
    by_month = {
        prefix: _summarize_items(source.loc[source['purchase_month'].eq(month)], 'reporting_category').add_prefix(f'{prefix}_')
        for prefix, month in (('baseline', baseline_month), ('comparison', comparison_month))
    }
    category_change = by_month['baseline'].join(by_month['comparison'], how='outer', validate='one_to_one').fillna(0)
    for prefix, month in (('baseline', baseline_month), ('comparison', comparison_month)):
        period_values = category_change[[f'{prefix}_item_count', f'{prefix}_merchandise_brl']].copy()
        period_values.columns = ['item_count', 'merchandise_brl']
        _check_totals(period_values.sum().to_frame().T, selected.loc[[month]], f'{prefix.capitalize()} category')
        category_change[f'{prefix}_item_count'] = category_change[f'{prefix}_item_count'].astype('int64')
    category_change['merchandise_change_brl'] = (category_change['comparison_merchandise_brl']
                                                  - category_change['baseline_merchandise_brl'])
    category_change = (category_change.reset_index()
                       .sort_values(['merchandise_change_brl', 'reporting_category'], ascending=[False, True], ignore_index=True))

    merchandise_brl = float(source['price'].sum())
    _check_totals(category_summary[['item_count', 'merchandise_brl']].sum().to_frame().T,
                  pd.DataFrame({'item_count': [len(source)], 'merchandise_brl': [merchandise_brl]}), 'Category')
    baseline, comparison = selected.loc[baseline_month], selected.loc[comparison_month]
    bridge = merchandise_bridge(baseline['item_count'], baseline['merchandise_brl'],
                                comparison['item_count'], comparison['merchandise_brl'])
    if not math.isclose(float(category_change['merchandise_change_brl'].sum()), bridge['observed_change_brl'],
                        rel_tol=0, abs_tol=BRL_TOLERANCE):
        raise ValueError('Category merchandise changes do not reconcile to the bridge')

    concentration, sellers_to_80_pct = concentration_table(ranked_sellers)
    top_20_share = concentration.loc[concentration['top_pct'].eq(20), 'merchandise_share_pct'].iat[0]
    observed = calendar.loc[calendar['has_dated_items'].fillna(False)]
    peak = observed.loc[observed['merchandise_value'].idxmax()]
    return {
        'monthly': calendar,
        'category_summary': category_summary,
        'category_change': category_change,
        'bridge': bridge,
        'sellers': {
            'seller_count': len(ranked_sellers),
            'sellers_to_80_pct': sellers_to_80_pct,
            'top_20_pct_share_pct': float(top_20_share) if pd.notna(top_20_share) else None,
        },
        'item_count': len(source),
        'merchandise_brl': merchandise_brl,
        'observed_months': len(observed),
        'verified_months': int(calendar['verified_comparable'].fillna(False).sum()),
        'peak_month': str(peak['purchase_month']),
        'peak_merchandise_brl': float(peak['merchandise_value']),
    }
