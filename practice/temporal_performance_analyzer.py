"""Lesson 3.8: auditable historical commercial, delivery and customer analytics.

Run --test without raw CSVs or preceding modules. Production mode imports
Lessons 3.6/3.7 locally. All timestamps follow the source's naive clock.
"""
from __future__ import annotations

import argparse
from math import isclose
import numpy as np
import pandas as pd

DATETIME_FORMAT = '%Y-%m-%d %H:%M:%S'
FINANCIAL_TOLERANCE = 0.01
SECONDS_PER_HOUR = 3600
SECONDS_PER_DAY = 86400
ROLLING_WINDOW_MONTHS = 3
ORDER_TIMESTAMP_COLUMNS = {
    'order_purchase_timestamp': 'purchase_timestamp',
    'order_approved_at': 'approval_timestamp',
    'order_delivered_carrier_date': 'carrier_timestamp',
    'order_delivered_customer_date': 'delivery_timestamp',
    'order_estimated_delivery_date': 'estimated_delivery_timestamp',
}
FREQUENCIES = {'daily': 'D', 'monthly': 'M', 'quarterly': 'Q-DEC', 'annual': 'Y-DEC'}
ITEM_KEYS = ['order_id', 'order_item_id']
MONEY = ['price', 'freight_value']
WEEKDAYS = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']


def require(df, columns):
    if not df.columns.is_unique:
        raise ValueError('Duplicate column labels')
    missing = set(columns) - set(df.columns)
    if missing:
        raise ValueError(f'Missing columns: {sorted(missing)}')


def text_values(s):
    s = s.astype('string')
    return s.mask(s.str.strip().eq('').fillna(False))


def key_check(df, keys):
    require(df, keys)
    if any(text_values(df[k]).isna().any() for k in keys) or df.duplicated(keys).any():
        raise ValueError(f'Invalid identity: {keys}')


def same_source(before, after, keys):
    """Exact value and identity preservation; representation dtype may differ."""
    key_check(before, keys)
    key_check(after, keys)
    pd.testing.assert_frame_equal(
        before.set_index(keys).sort_index(),
        after[before.columns].set_index(keys).sort_index(),
        check_dtype=False, check_exact=True,
    )


def percentage(n, d):
    return float(n / d * 100) if d > 0 else None


def money_equal(a, b):
    if pd.isna(a) or pd.isna(b):
        return bool(pd.isna(a) and pd.isna(b))
    return isclose(float(a), float(b), abs_tol=FINANCIAL_TOLERANCE, rel_tol=0)


def observed_sum(s):
    return s.sum(min_count=1)


def delivered(df):
    return df['order_status'].eq('delivered').fillna(False)


def in_window(s, start, end):
    return s.ge(start) & s.lt(end)


def boundary(value):
    result = pd.Timestamp(value)
    if pd.isna(result) or result.tzinfo is not None or result != result.normalize():
        raise ValueError('Boundaries must be valid timezone-naive midnight dates')
    return result


# TASK 1: Integration and observation configuration

def load_integrated_data():
    from dataset_integration_analyzer import load_all_datasets, prepare_order_items, build_analysis
    from seller_performance_analyzer import aggregate_orders
    datasets = load_all_datasets()
    clean, redundant, quarantined = prepare_order_items(datasets['order_items'])
    results = build_analysis(datasets, clean, redundant, quarantined, item_aggregator=aggregate_orders)
    if not results['reconciliation']['all_passed']:
        raise ValueError('Required Lesson 3.7 reconciliation failed')
    return results['integrated_items'], results['integrated_orders']


def validate_inputs(items, orders):
    key_check(items, ['source_row_id'])
    key_check(items, ITEM_KEYS)
    key_check(orders, ['order_id'])
    require(items, MONEY)
    require(orders, list(ORDER_TIMESTAMP_COLUMNS) + ['order_status', 'customer_unique_id',
        'item_merchandise_subtotal', 'item_coverage_suitable', 'average_review_score', 'review_identity_issue'])
    for column in MONEY:
        s = items[column]
        if not pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s) or pd.api.types.is_complex_dtype(s):
            raise ValueError(f'Expected numeric {column}')
        if not np.isfinite(s.to_numpy(dtype=float, na_value=np.nan)).all() or s.lt(0).any():
            raise ValueError(f'Invalid eligible item amounts: {column}')
    # Verify order-level monetary subtotals against the source item population.
    expected = orders['order_id'].map(items.groupby('order_id')['price'].sum())
    actual = pd.to_numeric(orders['item_merchandise_subtotal'], errors='raise')
    if not np.allclose(actual.to_numpy(dtype=float, na_value=np.nan), expected.to_numpy(dtype=float, na_value=np.nan),
                       atol=FINANCIAL_TOLERANCE, rtol=0, equal_nan=True):
        raise ValueError('Integrated order merchandise does not reconcile to eligible items')


def resolve_boundaries(orders, start=None, end=None, snapshot=None, confirmed=False):
    parsed, _ = convert_order_timestamps(orders)
    dates = parsed['purchase_timestamp'].dropna()
    if confirmed and (start is None or end is None):
        raise ValueError('Confirmed coverage requires explicit --start and --end')
    if (start is None or end is None) and dates.empty:
        raise ValueError('Cannot infer historical window without valid purchase dates')
    start = boundary(start) if start is not None else dates.min().normalize()
    end = boundary(end) if end is not None else dates.max().normalize() + pd.Timedelta(days=1)
    snapshot = boundary(snapshot) if snapshot is not None else end
    if not start < snapshot <= end:
        raise ValueError('Require start < snapshot <= exclusive end')
    return start, end, snapshot


# TASK 2: Timestamp conversion and safe attachment

def convert_order_timestamps(orders):
    require(orders, list(ORDER_TIMESTAMP_COLUMNS))
    result = orders.copy()
    audit = []
    for raw, parsed in ORDER_TIMESTAMP_COLUMNS.items():
        if parsed in orders.columns:
            raise ValueError(f'Reserved derived column: {parsed}')
        s = orders[raw]
        blank = s.astype('string').str.strip().eq('').fillna(False)
        missing = s.isna()
        converted = pd.to_datetime(s.mask(blank), format=DATETIME_FORMAT, errors='coerce')
        if isinstance(converted.dtype, pd.DatetimeTZDtype):
            raise ValueError('Timezone-aware source not supported by naive-clock policy')
        result[parsed] = converted
        audit.append({'source_column': raw, 'parsed_column': parsed, 'original_missing': int(missing.sum()),
            'blank_count': int(blank.sum()), 'failed_conversion': int((~missing & ~blank & converted.isna()).sum()),
            'final_missing': int(converted.isna().sum()), 'valid_count': int(converted.notna().sum()),
            'earliest': converted.min(), 'latest': converted.max()})
    return result, pd.DataFrame(audit)


def attach_purchase_timestamps(items, orders):
    """Local, grain-preserving equivalent of Lesson 3.7 audited_left_join.

    Avoids importing a prior script during tests; never calls map().all()
    on empty string arrays. The order lookup is authoritative.
    """
    key_check(orders, ['order_id'])
    key_check(items, ['source_row_id'])
    right = orders[['order_id', 'purchase_timestamp', 'order_status']].rename(columns={'order_status': 'temporal_order_status'})
    if (set(items.columns) & set(right.columns)) - {'order_id'} or 'temporal_order_match' in items:
        raise ValueError('Unexpected overlap in temporal order lookup')
    result = items.merge(right, on='order_id', how='left', validate='many_to_one', indicator='temporal_order_match')
    same_source(items, result, ['source_row_id'])
    matched = result['temporal_order_match'].eq('both')
    audit = {'input_rows': len(items), 'output_rows': len(result), 'matched_rows': int(matched.sum()),
             'unmatched_rows': int((~matched).sum()), 'undated_rows': int(result.purchase_timestamp.isna().sum()),
             'undated_merchandise': result.loc[result.purchase_timestamp.isna(), 'price'].sum()}
    return result, audit


# TASK 3: Chronology and calendar dimensions

def create_chronology_flags(orders):
    result = orders.copy()
    p, a, c, d, e = (result[k] for k in ORDER_TIMESTAMP_COLUMNS.values())
    comparisons = {'approval_before_purchase': (a, p), 'carrier_before_purchase': (c, p),
                   'carrier_before_approval': (c, a), 'delivery_before_purchase': (d, p),
                   'delivery_before_carrier': (d, c), 'delivery_before_approval': (d, a),
                   'estimate_before_purchase_day': (e.dt.normalize(), p.dt.normalize())}
    for name, (first, second) in comparisons.items():
        result[name] = first.notna() & second.notna() & first.lt(second)
    result['delivered_without_delivery_timestamp'] = delivered(result) & d.isna()
    result['missing_purchase_timestamp'] = p.isna()
    return result


def add_calendar_features(df, timestamp_column='purchase_timestamp'):
    result = df.copy()
    s = result[timestamp_column]
    result['purchase_day'] = s.dt.normalize()
    for column, freq in [('purchase_week', 'W-SUN'), ('purchase_month', 'M'), ('purchase_quarter', 'Q-DEC')]:
        result[column] = s.dt.to_period(freq)
    result['purchase_year'] = s.dt.year.astype('Int64')
    result['purchase_hour'] = s.dt.hour.astype('Int64')
    result['purchase_weekday_number'] = s.dt.day_of_week.astype('Int64')
    result['purchase_weekday'] = s.dt.day_name()
    result['is_weekend'] = (
    s.dt.day_of_week
    .ge(5)
    .astype('boolean')
    .where(s.notna())
    )
    return result


# TASK 4: Financial attribution and calendar reports

def financial_attribution(items, start, end, delivered_only=False):
    base = items.loc[items['temporal_order_status'].eq('delivered').fillna(False)] if delivered_only else items
    s = base.purchase_timestamp
    masks = {'in_window': in_window(s, start, end), 'undated': s.isna(),
             'out_of_window': s.notna() & ~in_window(s, start, end)}
    rows = []
    for label, mask in masks.items():
        part = base.loc[mask]
        rows.append({'population': label, 'item_count': len(part), 'merchandise_value': part.price.sum(),
                     'freight_charges': part.freight_value.sum()})
    return pd.DataFrame(rows).set_index('population')


def temporal_populations(items, orders, start, end, delivered_only=False):
    i = items.loc[in_window(items.purchase_timestamp, start, end)]
    o = orders.loc[in_window(orders.purchase_timestamp, start, end)]
    if delivered_only:
        i = i.loc[i.temporal_order_status.eq('delivered').fillna(False)]
        o = o.loc[delivered(o)]
    return i, o


def aggregate_temporal_performance(items, orders, frequency, observation_start, observation_end, *, delivered_only=False, coverage_confirmed=False):
    start, end = boundary(observation_start), boundary(observation_end)
    if end <= start:
        raise ValueError('Invalid observation interval')
    freq = FREQUENCIES.get(frequency, frequency)
    calendar = pd.period_range(start, end - pd.Timedelta(days=1), freq=freq, name='period')
    i, o = temporal_populations(items, orders, start, end, delivered_only)
    item_summary = i.groupby(i.purchase_timestamp.dt.to_period(freq)).agg(
        merchandise_value=('price', 'sum'), freight_charges=('freight_value', 'sum'),
        item_count=('order_id', 'size'), represented_orders=('order_id', 'nunique'))
    order_summary = o.assign(known_customer=text_values(o.customer_unique_id)).groupby(o.purchase_timestamp.dt.to_period(freq)).agg(
        source_order_count=('order_id', 'size'), distinct_known_customers=('known_customer', 'nunique'))
    result = item_summary.reindex(calendar).join(order_summary.reindex(calendar))
    result.index.name = 'period'
    result['full_calendar_period'] = [p.start_time >= start and (p + 1).start_time <= end for p in calendar]
    result['window_coverage_confirmed'] = bool(coverage_confirmed)
    base = items.loc[items.temporal_order_status.eq('delivered').fillna(False)] if delivered_only else items
    unknown_status_exists = text_values(items.temporal_order_status).isna().any()
    result['purchase_attribution_complete'] = not bool(base.purchase_timestamp.isna().any() or (delivered_only and unknown_status_exists))
    # A zero is a subtotal of dated eligible observations, NOT evidence of no real sales.
    for col in ['merchandise_value', 'freight_charges']:
        result[col] = result[col].fillna(0.0)
    for col in ['item_count', 'represented_orders', 'source_order_count', 'distinct_known_customers']:
        result[col] = result[col].fillna(0).astype('Int64')
    result['has_dated_items'] = result.item_count.gt(0)
    result['verified_comparable'] = (result.full_calendar_period & result.window_coverage_confirmed & result.purchase_attribution_complete)
    result['combined_item_value'] = result.merchandise_value + result.freight_charges
    result['average_item_price'] = result.merchandise_value / result.item_count.where(result.item_count.gt(0))
    result['merchandise_per_represented_order'] = result.merchandise_value / result.represented_orders.where(result.represented_orders.gt(0))
    return result.reset_index()


# TASK 5: Growth and purchase patterns

def add_growth_metrics(monthly_summary):
    result = monthly_summary.sort_values('period').reset_index(drop=True).copy()
    if len(result):
        periods = pd.PeriodIndex(result.period, freq='M')
        if not periods.equals(pd.period_range(periods[0], periods[-1], freq='M')):
            raise ValueError('Growth requires a complete unique monthly calendar')
    value = result.merchandise_value.astype('Float64')
    full = result.full_calendar_period.astype(bool)
    verified = result.verified_comparable.astype(bool)
    for lag, name in [(1, 'mom'), (12, 'yoy')]:
        prior = value.shift(lag)
        pair = full & full.shift(lag, fill_value=False)
        # When coverage is unverified, an absent record bin is not a confirmed zero.
        observed = result.has_dated_items | result.window_coverage_confirmed
        pair &= observed & observed.shift(lag, fill_value=False)
        growth = ((value - prior) / prior.where(prior.gt(0)) * 100).where(pair)
        result['previous_month_value' if lag == 1 else 'previous_year_value'] = prior
        result[f'observed_{name}_growth_pct'] = growth
        result[f'{name}_growth_pct'] = growth.where(verified & verified.shift(lag, fill_value=False))
        if lag == 1:
            result['mom_absolute_change'] = (value - prior).where(pair)
    eligible_observed = full & (result.has_dated_items | result.window_coverage_confirmed)
    result['observed_rolling_3_month_average'] = value.where(eligible_observed).rolling(ROLLING_WINDOW_MONTHS, min_periods=ROLLING_WINDOW_MONTHS).mean()
    result['rolling_3_month_average'] = value.where(verified).rolling(ROLLING_WINDOW_MONTHS, min_periods=ROLLING_WINDOW_MONTHS).mean()
    return result


def analyze_purchase_patterns(items, orders, start, end):
    i, o = temporal_populations(items, orders, start, end)
    reports = {}
    configs = [('weekday', 'purchase_weekday_number', range(7)), ('hour', 'purchase_hour', range(24)),
               ('calendar_month', None, range(1, 13)), ('weekend', 'is_weekend', [False, True])]
    for name, column, labels in configs:
        ik = i.purchase_timestamp.dt.month if column is None else i[column]
        ok = o.purchase_timestamp.dt.month if column is None else o[column]
        frame = i.groupby(ik).agg(merchandise_value=('price', 'sum'), freight_charges=('freight_value', 'sum'), item_count=('order_id', 'size')).reindex(labels, fill_value=0)
        frame['source_order_count'] = o.groupby(ok).size().reindex(labels, fill_value=0)
        frame.index.name = name
        reports[name] = frame
    days = pd.date_range(start, end - pd.Timedelta(days=1), freq='D')
    weekday_days = (
    pd.Series(days.day_of_week)
    .value_counts()
    .reindex(range(7), fill_value=0)
    )
    reports['weekday']['calendar_days_in_window'] = weekday_days
    reports['weekday']['orders_per_calendar_day'] = reports['weekday'].source_order_count / weekday_days.where(weekday_days.gt(0))
    reports['weekday_hour'] = pd.crosstab(o.purchase_weekday_number, o.purchase_hour).reindex(index=range(7), columns=range(24), fill_value=0)
    return reports


# TASK 6: Operational analytics

def valid_interval(start, end, divisor):
    return ((end - start).dt.total_seconds() / divisor).where(start.notna() & end.notna() & end.ge(start))


def calculate_delivery_metrics(orders):
    result = orders.copy()
    p, a, c, d, e = (result[k] for k in ORDER_TIMESTAMP_COLUMNS.values())
    for name, first, last, divisor in [
        ('approval_hours', p, a, SECONDS_PER_HOUR), ('purchase_to_carrier_days', p, c, SECONDS_PER_DAY),
        ('approval_to_carrier_days', a, c, SECONDS_PER_DAY), ('carrier_to_customer_days', c, d, SECONDS_PER_DAY),
        ('delivery_days', p, d, SECONDS_PER_DAY)]:
        result[name] = valid_interval(first, last, divisor)
    result['delivery_days'] = result.delivery_days.where(delivered(result))
    eligible = delivered(result) & result.delivery_days.notna() & e.notna() & e.dt.normalize().ge(p.dt.normalize())
    variance = (d.dt.normalize() - e.dt.normalize()).dt.days
    result['delivery_variance_days'] = variance.where(eligible).astype('Int64')
    result['on_time_delivery'] = variance.le(0).astype('boolean').where(eligible)
    result['delay_segment'] = pd.cut(result.delivery_variance_days.astype('float64'), [-np.inf, 0, 3, 7, np.inf],
        labels=['On time or early', '1–3 days late', '4–7 days late', '8+ days late'])
    return result


def delivery_summary(orders):
    scope = orders.loc[delivered(orders)]
    duration = scope.delivery_days
    classification = scope.on_time_delivery
    late = classification.eq(False).fillna(False)
    valid = int(classification.count())
    ontime = int(classification.eq(True).sum())
    result = {'total_orders': len(orders), 'delivered_orders': len(scope), 'not_recorded_delivered': len(orders)-len(scope),
        'valid_duration_count': int(duration.count()), 'duration_coverage_pct': percentage(duration.count(), len(scope)),
        'mean_delivery_days': duration.mean() if duration.count() else None,
        'median_delivery_days': duration.median() if duration.count() else None,
        'p90_delivery_days': duration.quantile(.9) if duration.count() else None,
        'valid_comparison_count': valid, 'comparison_coverage_pct': percentage(valid, len(scope)),
        'on_time_count': ontime, 'late_count': int(late.sum()), 'on_time_rate_pct': percentage(ontime, valid),
        'late_rate_pct': percentage(late.sum(), valid), 'mean_days_late': scope.loc[late, 'delivery_variance_days'].mean(),
        'missing_actual_delivery_count': int(scope.delivery_timestamp.isna().sum()),
        'missing_purchase_count': int(scope.purchase_timestamp.isna().sum()),
        'invalid_purchase_to_delivery_count': int(scope.delivery_before_purchase.sum()),
        'missing_estimate_count': int(scope.estimated_delivery_timestamp.isna().sum()),
        'invalid_estimate_count': int(scope.estimate_before_purchase_day.sum())}
    for name in ['approval_hours', 'purchase_to_carrier_days', 'approval_to_carrier_days', 'carrier_to_customer_days']:
        result[f'mean_{name}'] = orders[name].mean()
        result[f'valid_{name}_count'] = int(orders[name].count())
    return result


def summarize_delivery_performance(orders):
    monthly = [{'period': period, **delivery_summary(group)} for period, group in orders.loc[orders.purchase_timestamp.notna()].groupby('purchase_month')]
    return {'overall': delivery_summary(orders), 'monthly': pd.DataFrame(monthly),
            'undated_orders': int(orders.purchase_timestamp.isna().sum())}


# TASK 7: Satisfaction

def analyze_delivery_satisfaction(orders):
    base = orders.loc[delivered(orders)].copy()
    base['usable_score'] = pd.to_numeric(base.average_review_score, errors='coerce').astype('Float64')
    base['usable_score'] = base.usable_score.where(base.usable_score.between(1, 5))
    base['punctuality_group'] = base.on_time_delivery.map({True: 'On time', False: 'Late'}).astype('string').fillna('Unknown')
    def summarize(frame, group, labels):
        summary = frame.groupby(group, observed=True).agg(order_count=('order_id', 'size'),
            usable_review_count=('usable_score', 'count'), average_review_score=('usable_score', 'mean')).reindex(labels)
        for col in ['order_count', 'usable_review_count']:
            summary[col] = summary[col].fillna(0).astype('Int64')
        summary['review_coverage_pct'] = summary.usable_review_count / summary.order_count.where(summary.order_count.gt(0)) * 100
        return summary
    labels = ['On time', 'Late', 'Unknown']
    return {'punctuality': summarize(base, 'punctuality_group', labels),
        'severity': summarize(base, 'delay_segment', ['On time or early', '1–3 days late', '4–7 days late', '8+ days late']),
        'excluding_identity_issues': summarize(base.loc[~base.review_identity_issue.astype('boolean').fillna(True)], 'punctuality_group', labels)}


# TASK 8: RFM

def customer_population(orders, start, end):
    known = text_values(orders.customer_unique_id)
    eligible = delivered(orders) & in_window(orders.purchase_timestamp, start, end) & known.notna()
    result = orders.loc[eligible].copy()
    result['customer_unique_id'] = known.loc[eligible]
    return result


def build_customer_rfm(orders, snapshot_date, observation_start=None):
    snapshot = boundary(snapshot_date)
    start = boundary(observation_start) if observation_start is not None else pd.Timestamp('1900-01-01')
    pop = customer_population(orders, start, snapshot)
    pop['observed_amount'] = pd.to_numeric(pop.item_merchandise_subtotal, errors='coerce').astype('Float64')
    pop['observed_amount'] = pop.observed_amount.where(np.isfinite(pop.observed_amount).fillna(False) & pop.observed_amount.ge(0))
    pop['complete_amount'] = pop.item_coverage_suitable.astype('boolean').fillna(False) & pop.observed_amount.notna()
    if 'unattributed_item_exclusions_exist' in pop:
        pop['complete_amount'] &= ~pop.unattributed_item_exclusions_exist.astype('boolean').fillna(True)
    rfm = pop.groupby('customer_unique_id', as_index=False).agg(first_purchase_date=('purchase_timestamp', 'min'),
        last_purchase_date=('purchase_timestamp', 'max'), frequency=('order_id', 'nunique'),
        observed_monetary_subtotal=('observed_amount', observed_sum), complete_monetary_order_count=('complete_amount', 'sum'))
    rfm['recency_days'] = (snapshot - rfm.last_purchase_date.dt.normalize()).dt.days.astype('Int64')
    rfm['monetary_coverage_complete'] = rfm.complete_monetary_order_count.eq(rfm.frequency)
    rfm['monetary_value'] = rfm.observed_monetary_subtotal.where(rfm.monetary_coverage_complete)
    audit = {'eligible_orders': len(pop), 'eligible_customers': len(rfm), 'repeat_customers': int(rfm.frequency.ge(2).sum()),
        'delivered_missing_purchase': int((delivered(orders) & orders.purchase_timestamp.isna()).sum()),
        'dated_delivered_missing_customer': int((delivered(orders) & in_window(orders.purchase_timestamp, start, snapshot) & text_values(orders.customer_unique_id).isna()).sum()),
        'dated_delivered_outside_window': int((delivered(orders) & orders.purchase_timestamp.notna() & ~in_window(orders.purchase_timestamp, start, snapshot)).sum()),
        'incomplete_monetary_customers': int((~rfm.monetary_coverage_complete).sum()),
        'observed_monetary_subtotal': observed_sum(pop.observed_amount), 'population': pop}
    return rfm, audit


# TASK 9: Cohorts

def build_retention_cohorts(orders, observation_start, observation_end, *, coverage_confirmed=False):
    start, end = boundary(observation_start), boundary(observation_end)
    if end <= start:
        raise ValueError('Invalid cohort observation interval')
    pop = customer_population(orders, start, end)
    pop['purchase_month'] = pop.purchase_timestamp.dt.to_period('M')
    pop['cohort_month'] = pop.groupby('customer_unique_id')['purchase_month'].transform('min')
    p, c = pop.purchase_month, pop.cohort_month
    pop['cohort_age'] = ((p.dt.year-c.dt.year)*12+p.dt.month-c.dt.month).astype('Int64')
    sizes = pop.groupby('cohort_month').customer_unique_id.nunique().sort_index()
    last = (end - pd.Timedelta(days=1)).to_period('M')
    max_age = max((last.ordinal - month.ordinal for month in sizes.index), default=-1)
    ages = list(range(max_age+1))
    counts = pd.DataFrame(index=sizes.index, columns=ages, dtype='Float64')
    observed = counts.copy()
    if not pop.empty:
        activity = pop.groupby(['cohort_month', 'cohort_age']).customer_unique_id.nunique()
        for month in sizes.index:
            for age in ages:
                target = month + age
                if target > last:
                    continue
                n = activity.get((month, age), 0)
                full = target.start_time >= start and (target+1).start_time <= end
                # Raw observed counts retain partial periods but not future cells.
                counts.loc[month, age] = n if n or coverage_confirmed else pd.NA
                # Retention is conditional on dated known-identity customers.
                # For unverified windows, positive observed rates are provisional;
                # zero activity is left unknown. Partial months are masked.
                if full and (month.start_time >= start) and (n or coverage_confirmed):
                    observed.loc[month, age] = n / sizes.loc[month] * 100
    attribution_complete = not bool((delivered(orders) & (orders.purchase_timestamp.isna() | (in_window(orders.purchase_timestamp, start, end) & text_values(orders.customer_unique_id).isna()))).any())
    verified = observed.copy()
    # Mask verified results without destroying the conditional observed matrix.
    if not (coverage_confirmed and attribution_complete):
        verified.loc[:, :] = pd.NA
    return {'cohort_counts': counts, 'cohort_sizes': sizes, 'retention_matrix': observed,
        'verified_retention_matrix': verified, 'cohort_orders': pop,
        'coverage_audit': {'window_coverage_confirmed': bool(coverage_confirmed), 'purchase_and_identity_attribution_complete': attribution_complete,
            'partial_initial_month': start.day != 1, 'partial_final_month': end.day != 1,
            'eligible_orders': len(pop), 'eligible_customers': int(sizes.sum())}}


# TASK 10: Independent reconciliation

def reconcile_temporal_analysis(source_items, temporal_items, source_orders, temporal_orders, reports):
    start, end, snapshot = reports['boundaries']
    checks = {}
    for label, before, after, keys in [('items', source_items, temporal_items, ['source_row_id']), ('orders', source_orders, temporal_orders, ['order_id'])]:
        try:
            same_source(before, after, keys)
            checks[f'{label}_source_preserved'] = True
        except (ValueError, AssertionError, KeyError):
            checks[f'{label}_source_preserved'] = False
    expected_dates = temporal_items.order_id.map(temporal_orders.set_index('order_id').purchase_timestamp)
    checks['item_date_attachment'] = bool((expected_dates.eq(temporal_items.purchase_timestamp) | (expected_dates.isna() & temporal_items.purchase_timestamp.isna())).all())
    for label, only in [('all', False), ('delivered', True)]:
        base = temporal_items.loc[temporal_items.temporal_order_status.eq('delivered').fillna(False)] if only else temporal_items
        attr = reports['attribution'][label]
        checks[f'{label}_attribution_count'] = attr.item_count.sum() == len(base)
        expected_parts = {'in_window': in_window(base.purchase_timestamp, start, end),
                          'undated': base.purchase_timestamp.isna(),
                          'out_of_window': base.purchase_timestamp.notna() & ~in_window(base.purchase_timestamp, start, end)}
        checks[f'{label}_attribution_groups'] = all(
            attr.loc[k, 'item_count'] == int(mask.sum())
            and money_equal(attr.loc[k, 'merchandise_value'], base.loc[mask, 'price'].sum())
            and money_equal(attr.loc[k, 'freight_charges'], base.loc[mask, 'freight_value'].sum())
            for k, mask in expected_parts.items())
        for src, target in [('price', 'merchandise_value'), ('freight_value', 'freight_charges')]:
            checks[f'{label}_{src}_attribution'] = money_equal(attr[target].sum(), base[src].sum())
        i, o = temporal_populations(temporal_items, temporal_orders, start, end, only)
        for freq_name, freq in FREQUENCIES.items():
            table = reports['commercial'][label][freq_name].set_index('period')
            expected = i.groupby(i.purchase_timestamp.dt.to_period(freq)).agg(merchandise_value=('price','sum'), freight_charges=('freight_value','sum'), item_count=('order_id','size'), represented_orders=('order_id','nunique'))
            expected_orders = o.groupby(o.purchase_timestamp.dt.to_period(freq)).size()
            checks[f'{label}_{freq_name}_calendar'] = table.index.equals(pd.period_range(start, end-pd.Timedelta(days=1), freq=freq, name='period'))
            for col in ['merchandise_value','freight_charges','item_count','represented_orders']:
                want = expected[col].reindex(table.index, fill_value=0)
                checks[f'{label}_{freq_name}_{col}_groups'] = bool(np.allclose(table[col].to_numpy(dtype=float), want.to_numpy(dtype=float), rtol=0, atol=FINANCIAL_TOLERANCE if col in ['merchandise_value','freight_charges'] else 0))
            checks[f'{label}_{freq_name}_money_total'] = money_equal(table.merchandise_value.sum(), i.price.sum()) and money_equal(table.freight_charges.sum(), i.freight_value.sum())
            checks[f'{label}_{freq_name}_counts'] = table.item_count.sum()==len(i) and table.source_order_count.sum()==len(o) and np.array_equal(table.source_order_count.to_numpy(dtype=int), expected_orders.reindex(table.index, fill_value=0).to_numpy(dtype=int))
    d = reports['delivery']['overall']
    checks['delivery_partition'] = d['on_time_count'] + d['late_count'] == d['valid_comparison_count'] == temporal_orders.loc[temporal_orders.purchase_in_window | temporal_orders.purchase_timestamp.isna(), 'on_time_delivery'].count()
    checks['delivery_nonnegative'] = all(temporal_orders[col].dropna().ge(0).all() for col in ['approval_hours','purchase_to_carrier_days','approval_to_carrier_days','carrier_to_customer_days','delivery_days'])
    rfm = reports['rfm'].set_index('customer_unique_id')
    pop = customer_population(temporal_orders, start, snapshot)
    expected_f = pop.groupby('customer_unique_id').order_id.nunique()
    expected_m = pop.groupby('customer_unique_id').item_merchandise_subtotal.agg(observed_sum)
    checks['rfm_frequencies'] = set(rfm.index)==set(expected_f.index) and np.array_equal(rfm.frequency.to_numpy(dtype=int), expected_f.reindex(rfm.index).to_numpy(dtype=int))
    checks['rfm_monetary'] = money_equal(observed_sum(rfm.observed_monetary_subtotal), observed_sum(pop.item_merchandise_subtotal)) and all(money_equal(rfm.loc[k,'observed_monetary_subtotal'], expected_m.loc[k]) for k in rfm.index if k in expected_m.index)
    cohort = reports['cohorts']; matrix = cohort['retention_matrix']; counts = cohort['cohort_counts']; sizes = cohort['cohort_sizes']
    checks['cohort_month_zero_counts'] = sizes.empty or (counts[0].eq(sizes).fillna(False)).all()
    checks['cohort_rate_bounds'] = bool(((matrix.ge(0) & matrix.le(100)) | matrix.isna()).fillna(False).to_numpy(dtype=bool).all())
    checks['cohort_month_zero_rates'] = sizes.empty or all(pd.isna(matrix.loc[k,0]) or matrix.loc[k,0]==100 for k in sizes.index)
    checks['cohort_future_unavailable'] = all(pd.isna(matrix.loc[k,a]) and pd.isna(counts.loc[k,a]) for k in sizes.index for a in matrix.columns if (k+a).start_time>=end)
    checks['cohort_customers'] = sizes.sum()==customer_population(temporal_orders,start,end).customer_unique_id.nunique()
    checks = {k: bool(v) for k,v in checks.items()}
    return {'checks': checks, 'all_passed': all(checks.values())}


def build_temporal_analysis(integrated_items, integrated_orders, observation_start, observation_end, snapshot_date, *, coverage_confirmed=False):
    validate_inputs(integrated_items, integrated_orders)
    start, end, snapshot = map(boundary, (observation_start, observation_end, snapshot_date))
    if not start < snapshot <= end:
        raise ValueError('Require start < snapshot <= exclusive end')
    orders, timestamp_audit = convert_order_timestamps(integrated_orders)
    orders = add_calendar_features(create_chronology_flags(orders))
    orders = calculate_delivery_metrics(orders)
    items, attachment_audit = attach_purchase_timestamps(integrated_items, orders)
    items = add_calendar_features(items)
    for frame in (items, orders):
        frame['purchase_in_window'] = in_window(frame.purchase_timestamp,start,end)
    commercial = {}; attribution = {}
    for label, only in [('all',False),('delivered',True)]:
        attribution[label] = financial_attribution(items,start,end,only)
        commercial[label] = {name: aggregate_temporal_performance(items,orders,freq,start,end,delivered_only=only,coverage_confirmed=coverage_confirmed) for name,freq in FREQUENCIES.items()}
        commercial[label]['monthly'] = add_growth_metrics(commercial[label]['monthly'])
    rfm, rfm_audit = build_customer_rfm(orders,snapshot,start)
    # Operational overall includes undated orders, but excludes known out-of-window purchases.
    operational = orders.loc[orders.purchase_in_window | orders.purchase_timestamp.isna()]
    reports = {'boundaries': (start,end,snapshot), 'coverage_confirmed': coverage_confirmed,
        'timestamp_audit': timestamp_audit, 'attachment_audit': attachment_audit,
        'chronology_audit': orders[[c for c in orders if c.endswith('_before_purchase') or c in ['carrier_before_approval','delivery_before_carrier','delivery_before_approval','estimate_before_purchase_day','delivered_without_delivery_timestamp','missing_purchase_timestamp']]].sum(),
        'commercial': commercial, 'attribution': attribution, 'patterns': analyze_purchase_patterns(items,orders,start,end),
        'delivery': summarize_delivery_performance(operational), 'satisfaction': analyze_delivery_satisfaction(operational),
        'rfm': rfm, 'rfm_audit': rfm_audit, 'cohorts': build_retention_cohorts(orders,start,end,coverage_confirmed=coverage_confirmed),
        'temporal_items': items, 'temporal_orders': orders}
    reports['reconciliation'] = reconcile_temporal_analysis(integrated_items,items,integrated_orders,orders,reports)
    return reports


def print_temporal_report(results):
    def section(title, obj):
        print('\n'+'='*72+'\n'+title+'\n'+'='*72)
        if isinstance(obj, dict):
            for k,v in obj.items():
                if not isinstance(v,(pd.DataFrame,pd.Series,dict)):
                    print(f'{k}: {v}')
        else:
            
            if isinstance(obj, pd.DataFrame):

                display_df = obj.copy()

                float_columns = display_df.select_dtypes(
                    include=["floating"]
                ).columns

                display_df[float_columns] = (
                    display_df[float_columns].round(2)
                )

                print(display_df.to_string())

            else:

                print(obj.to_string())

    start,end,snapshot = results['boundaries']
    print(f'Purchase window: [{start}, {end}); RFM snapshot: {snapshot}')
    print(f'Window coverage confirmed by analyst: {results["coverage_confirmed"]}')
    section('Timestamp conversion audit',results['timestamp_audit'])
    section('Chronology flags (overlapping)',results['chronology_audit'])
    section('Purchase date attachment',results['attachment_audit'])
    for label in ('all','delivered'):
        section(f'{label}: financial attribution',results['attribution'][label])
        for freq in ('daily','monthly','quarterly','annual'):
            table=results['commercial'][label][freq]
            section(f'{label}: {freq} commercial performance'+(' (last 10 rows)' if freq=='daily' else ''),table.tail(10) if freq=='daily' else table)
    for name,table in results['patterns'].items(): section(f'Purchase pattern: {name}',table)
    section('Delivery KPIs: in-window + undated orders; final observed outcomes',results['delivery']['overall'])
    section('Monthly delivery KPIs by purchase month',results['delivery']['monthly'])
    for name,table in results['satisfaction'].items(): section(f'Satisfaction: {name}',table)
    section('RFM coverage',results['rfm_audit'])
    section('RFM sample (first 10 customers)',results['rfm'].head(10))
    section('Cohort coverage',results['cohorts']['coverage_audit'])
    section('Conditional observed cohort retention (%)',results['cohorts']['retention_matrix'])
    section('Verified cohort retention (%)',results['cohorts']['verified_retention_matrix'])
    section('Reconciliation',pd.Series(results['reconciliation']['checks']).map({True:'PASS',False:'FAIL'}))
    print('\nLimitations: dated subtotals are not confirmed complete sales; naive clock; calendar-day estimate;')
    print('final observed delivered status is retrospective, not point-in-time; merchandise is not profit or CLV.')
    print('Operational outcomes may occur after purchase window end. Missing dates and review selection can bias KPIs.')


# TASK 10: Controlled tests (no source files required)

def build_test_datasets():
    def ts(day, hour='10:00:00'):
        return f'2018-{day} {hour}'
    orders = pd.DataFrame({
        'order_id': [f'A{i:03d}' for i in range(1,9)],
        'customer_unique_id': ['U001','U002','U001','U003','U002','U004','U005','U006'],
        'order_status': ['delivered','delivered','delivered','canceled','delivered','delivered','delivered','shipped'],
        'order_purchase_timestamp': [ts('01-10'),ts('01-20'),ts('02-10'),ts('02-20'),ts('03-05'),ts('03-15'),'invalid',ts('04-10')],
        'order_approved_at': [ts('01-10','12:00:00'),ts('01-20','12:00:00'),ts('02-10','12:00:00'),None,ts('03-05','12:00:00'),ts('03-15','12:00:00'),None,ts('04-10','12:00:00')],
        'order_delivered_carrier_date': [ts('01-11'),ts('01-22'),ts('02-11'),None,ts('03-06'),ts('03-16'),None,ts('04-12')],
        'order_delivered_customer_date': [ts('01-15'),ts('01-28'),ts('02-13','22:00:00'),None,None,ts('03-14'),ts('04-03'),None],
        'order_estimated_delivery_date': [ts(day,'00:00:00') for day in ['01-15','01-25','02-14','02-27','03-12','03-20','04-04','04-20']],
        'item_merchandise_subtotal': [150,200,300,80,120,150,90,None],
        'item_freight_subtotal': [15,20,30,8,12,15,9,None],
        'eligible_item_count': [2,1,1,1,1,1,1,0],
        'item_coverage_suitable': [True]*7+[False],
        'average_review_score': [5,2,4,None,3,1,5,None],
        'review_identity_issue': [False]*8,
    })
    items = pd.DataFrame({'source_row_id': list(range(8)),
        'order_id': ['A001','A001','A002','A003','A004','A005','A006','A007'],
        'order_item_id': [1,2,1,1,1,1,1,1], 'product_id': ['P001','P002','P001','P003','P004','P002','P003','P001'],
        'seller_id': ['S001','S002','S001','S001','S002','S002','S001','S002'],
        'price': [100,50,200,300,80,120,150,90], 'freight_value': [10,5,20,30,8,12,15,9]})
    return items, orders


def run_temporal_tests():
    import unittest
    start,end,snapshot = map(pd.Timestamp, ['2018-01-01','2018-05-01','2018-05-01'])
    class TemporalTests(unittest.TestCase):
        @classmethod
        def setUpClass(cls):
            cls.items, cls.orders = build_test_datasets()
            cls.original_items,cls.original_orders = cls.items.copy(deep=True),cls.orders.copy(deep=True)
            cls.r = build_temporal_analysis(cls.items,cls.orders,start,end,snapshot,coverage_confirmed=True)
            cls.t = cls.r['temporal_orders'].set_index('order_id')
            cls.monthly = cls.r['commercial']['all']['monthly']
        def test_01_valid_timestamp(self):
            self.assertEqual(self.t.loc['A001','purchase_timestamp'],pd.Timestamp('2018-01-10 10:00'))
        def test_02_invalid_timestamp(self):
            self.assertTrue(pd.isna(self.t.loc['A007','purchase_timestamp']))
            self.assertEqual(self.r['timestamp_audit'].iloc[0].failed_conversion,1)
        def test_03_missing_and_blank(self):
            o=self.orders.copy(); o.loc[0,'order_purchase_timestamp']='  '; o.loc[1,'order_purchase_timestamp']=None
            _,a=convert_order_timestamps(o)
            self.assertEqual(tuple(a.iloc[0][['original_missing','blank_count','failed_conversion','final_missing']]),(1,1,1,3))
        def test_04_source_preservation(self):
            pd.testing.assert_frame_equal(self.items,self.original_items); pd.testing.assert_frame_equal(self.orders,self.original_orders)
            self.assertTrue(self.r['reconciliation']['all_passed'])
        def test_05_attachment(self):
            self.assertEqual(self.r['attachment_audit']['matched_rows'],8)
            self.assertEqual(self.r['attachment_audit']['undated_rows'],1)
        def test_06_attribution(self):
            a=self.r['attribution']['all']; self.assertEqual(a.merchandise_value.tolist(),[1000,90,0]); self.assertEqual(a.freight_charges.sum(),109)
            self.assertEqual(self.r['attribution']['delivered'].merchandise_value.sum(),1010)
        def test_07_calendar(self):
            self.assertEqual(self.monthly.merchandise_value.tolist(),[350,380,270,0]); self.assertEqual(self.monthly.source_order_count.tolist(),[2,2,2,1])
        def test_08_frequencies(self):
            for table in self.r['commercial']['all'].values(): self.assertEqual(table.merchandise_value.sum(),1000)
        def test_09_growth_denominators(self):
            m=self.monthly.copy(); m.loc[1,'merchandise_value']=0
            self.assertTrue(pd.isna(add_growth_metrics(m).loc[2,'observed_mom_growth_pct']))
            self.assertAlmostEqual(self.monthly.loc[1,'observed_mom_growth_pct'],100*30/350)
            m.loc[1,'merchandise_value']=pd.NA
            self.assertTrue(pd.isna(add_growth_metrics(m).loc[2,'observed_mom_growth_pct']))
        def test_10_partial_and_verified(self):
            self.assertTrue(self.monthly.mom_growth_pct.isna().all())
            m=self.monthly.copy(); m.loc[1,'full_calendar_period']=False
            self.assertTrue(pd.isna(add_growth_metrics(m).loc[2,'observed_mom_growth_pct']))
            self.assertAlmostEqual(self.monthly.loc[2,'observed_rolling_3_month_average'],1000/3)
            self.assertTrue(self.monthly.rolling_3_month_average.isna().all())
        def test_11_negative_duration(self):
            self.assertTrue(self.t.loc['A006','delivery_before_purchase']); self.assertTrue(pd.isna(self.t.loc['A006','delivery_days']))
        def test_12_fractional_duration(self):
            self.assertEqual(self.t.loc['A003','delivery_days'],3.5)
            self.assertAlmostEqual(self.r['delivery']['overall']['p90_delivery_days'],7.4)
        def test_13_same_day_delivery(self):
            self.assertTrue(self.t.loc['A001','on_time_delivery'])
        def test_14_unknown_delivery(self):
            self.assertTrue(pd.isna(self.t.loc['A005','on_time_delivery']))
        def test_15_delivery_partition(self):
            d=self.r['delivery']['overall']; self.assertEqual((d['delivered_orders'],d['valid_comparison_count'],d['on_time_count'],d['late_count']),(6,3,2,1)); self.assertAlmostEqual(d['mean_delivery_days'],5.5)
        def test_16_reviews(self):
            r=self.r['satisfaction']['punctuality']; self.assertEqual(r.loc['On time','average_review_score'],4.5); self.assertEqual(r.loc['Late','average_review_score'],2)
            empty_review=self.r['temporal_orders'].copy(); empty_review['average_review_score']=pd.NA
            self.assertTrue(analyze_delivery_satisfaction(empty_review)['punctuality'].average_review_score.isna().all())
        def test_17_rfm(self):
            r=self.r['rfm'].set_index('customer_unique_id'); self.assertEqual(r.frequency.tolist(),[2,2,1]); self.assertEqual(r.recency_days.tolist(),[80,57,47]); self.assertEqual(r.monetary_value.tolist(),[450,320,150])
        def test_18_snapshot(self):
            r,a=build_customer_rfm(self.r['temporal_orders'],'2018-02-01',start); self.assertEqual(a['eligible_orders'],2); self.assertEqual(r.frequency.sum(),2)
        def test_19_incomplete_monetary(self):
            o=self.r['temporal_orders'].copy(); o.loc[o.order_id.eq('A001'),'item_coverage_suitable']=False
            r,_=build_customer_rfm(o,snapshot,start); u=r.set_index('customer_unique_id').loc['U001']; self.assertEqual(u.frequency,2); self.assertEqual(u.observed_monetary_subtotal,450); self.assertTrue(pd.isna(u.monetary_value))
        def test_20_cross_year(self):
            o=self.r['temporal_orders'].iloc[[0,2]].copy(); o['purchase_timestamp']=pd.to_datetime(['2017-12-20','2018-01-05']); c=build_retention_cohorts(o,'2017-12-01','2018-02-01',coverage_confirmed=True); self.assertEqual(c['cohort_orders'].cohort_age.tolist(),[0,1])
        def test_21_distinct_customers(self):
            o=self.r['temporal_orders'].copy(); extra=o.iloc[[0]].copy(); extra['order_id']='A999'; c=build_retention_cohorts(pd.concat([o,extra]),start,end,coverage_confirmed=True); self.assertEqual(c['cohort_sizes'].loc[pd.Period('2018-01')],2)
        def test_22_zero_vs_unobserved(self):
            m=self.r['cohorts']['retention_matrix']; self.assertEqual(m.loc[pd.Period('2018-01')].tolist(),[100,50,50,0]); self.assertTrue(pd.isna(m.loc[pd.Period('2018-03'),2])); self.assertTrue(self.r['cohorts']['verified_retention_matrix'].isna().all().all())
        def test_23_offsetting_errors(self):
            import copy
            r=copy.deepcopy(self.r); m=r['commercial']['all']['monthly']; m.loc[0,'merchandise_value']+=50; m.loc[1,'merchandise_value']-=50
            check=reconcile_temporal_analysis(self.items,r['temporal_items'],self.orders,r['temporal_orders'],r)
            self.assertFalse(check['all_passed']); self.assertFalse(check['checks']['all_monthly_merchandise_value_groups'])
        def test_24_empty_population(self):
            o=self.orders.copy(); o['order_status']='canceled'
            r=build_temporal_analysis(self.items,o,start,end,snapshot,coverage_confirmed=True)
            self.assertTrue(r['reconciliation']['all_passed']); self.assertIsNone(r['delivery']['overall']['on_time_rate_pct']); self.assertTrue(r['rfm'].empty); self.assertTrue(r['cohorts']['retention_matrix'].empty)
        def test_25_outside_window(self):
            r=build_temporal_analysis(self.items,self.orders,'2018-02-01',end,snapshot,coverage_confirmed=True)
            self.assertEqual(r['attribution']['all'].loc['out_of_window','merchandise_value'],350); self.assertTrue(r['reconciliation']['all_passed'])
        def test_26_orphan_and_empty_lookup(self):
            i=self.items.iloc[:1].copy(); o=self.r['temporal_orders'].iloc[:0].copy()
            i['order_id']=i.order_id.astype('string'); o['order_id']=o.order_id.astype('string')
            joined,a=attach_purchase_timestamps(i,o); self.assertEqual(a['unmatched_rows'],1); self.assertTrue(joined.purchase_timestamp.isna().all())
        def test_27_empty_inputs(self):
            r=build_temporal_analysis(self.items.iloc[:0],self.orders.iloc[:0],start,end,snapshot,coverage_confirmed=True)
            self.assertTrue(r['reconciliation']['all_passed']); self.assertTrue(r['rfm'].empty)
        def test_28_verified_growth(self):
            i=self.items.loc[self.items.order_id.ne('A007')]; o=self.orders.loc[self.orders.order_id.ne('A007')]
            r=build_temporal_analysis(i,o,start,end,snapshot,coverage_confirmed=True)
            self.assertAlmostEqual(r['commercial']['all']['monthly'].loc[1,'mom_growth_pct'],100*30/350)
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(TemporalTests)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise SystemExit(1)
    print(f'All {result.testsRun} temporal test groups passed successfully.')


def main(observation_start=None, observation_end=None, snapshot_date=None, coverage_confirmed=False):
    items, orders=load_integrated_data()
    start,end,snapshot=resolve_boundaries(orders,observation_start,observation_end,snapshot_date,coverage_confirmed)
    results=build_temporal_analysis(items,orders,start,end,snapshot,coverage_confirmed=coverage_confirmed)
    if not results['reconciliation']['all_passed']:
        failed=[k for k,v in results['reconciliation']['checks'].items() if not v]
        raise ValueError(f'Temporal reconciliation failed: {failed}')
    print_temporal_report(results)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--test',action='store_true',help='Run synthetic regression tests')
    parser.add_argument('--start',help='Inclusive purchase window date (YYYY-MM-DD)')
    parser.add_argument('--end',help='Exclusive purchase window date (YYYY-MM-DD)')
    parser.add_argument('--snapshot',help='Exclusive historical RFM date (YYYY-MM-DD)')
    parser.add_argument('--confirm-coverage',action='store_true',help='Use only when explicit start/end source coverage has been independently established')
    args=parser.parse_args()
    if args.test: run_temporal_tests()
    else: main(args.start,args.end,args.snapshot,args.confirm_coverage)
