"""Profile recorded merchandise, delivery performance, and customer behavior."""

from __future__ import annotations

import argparse
from copy import deepcopy
from math import ceil, isclose
import sys
import unittest

import numpy as np
import pandas as pd

FINANCIAL_TOLERANCE = 0.01
IQR_MULTIPLIER = 1.5
ZSCORE_THRESHOLD = 3.0
DEFAULT_DDOF = 1
MIN_CORRELATION_PAIRS = 3
SMALL_GROUP_THRESHOLD = 30
PERCENTILES = [0.01, 0.05, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
DURATIONS = ['approval_hours', 'purchase_to_carrier_days',
             'approval_to_carrier_days', 'carrier_to_customer_days',
             'delivery_days', 'delivery_variance_days']
QUALITY = ['original_missing', 'blank', 'boolean', 'failed_conversion',
           'nonfinite', 'domain_invalid', 'valid']


def percentage(n, d):
    """Undefined denominators produce NaN, never a fabricated zero percent."""
    return float(n / d * 100) if d > 0 else float('nan')


def require(df, columns):
    if not df.columns.is_unique or not df.index.is_unique:
        raise ValueError('Unique column labels and row index required')
    missing = set(columns) - set(df.columns)
    if missing:
        raise ValueError(f'Missing required columns: {sorted(missing)}')


def text_values(s):
    s = s.astype('string')
    return s.mask(s.str.strip().eq('').fillna(False))


def key_check(df, keys):
    require(df, keys)
    if any(text_values(df[k]).isna().any() for k in keys) or df.duplicated(keys).any():
        raise ValueError(f'Invalid or duplicate identity: {keys}')


def optional_column(df, name):
    """Absent optional metrics are explicit unavailable populations."""
    return df[name] if name in df else pd.Series(pd.NA, index=df.index, dtype='Float64')


def prepare_numeric_series(values, *, minimum=None, maximum=None):
    """Return indexed finite float64 observations and an exclusive quality audit.

    Boolean, complex and datetime-like objects are not numerical measurements.
    Conversion is explicit; blank strings are not conflated with conversion errors.
    Duplicate indexes are rejected because flags must identify exactly one row.
    """
    s = values.copy() if isinstance(values, pd.Series) else pd.Series(values, dtype=object)
    if not s.index.is_unique:
        raise ValueError('Numeric input needs a unique source index')
    for bound in (minimum, maximum):
        if bound is not None and (isinstance(bound, (bool, np.bool_)) or not np.isfinite(bound)):
            raise ValueError('Domain bounds must be finite real numbers')
    if minimum is not None and maximum is not None and minimum > maximum:
        raise ValueError('minimum exceeds maximum')
    missing = s.isna().to_numpy(dtype=bool)
    blank = np.array([isinstance(v, str) and not v.strip() for v in s], dtype=bool)
    boolean = np.array([isinstance(v, (bool, np.bool_)) for v in s], dtype=bool)
    forbidden = np.array([isinstance(v, (complex, np.complexfloating, pd.Timestamp,
                                       pd.Timedelta, np.datetime64, np.timedelta64))
                          for v in s], dtype=bool)
    candidate = s.astype(object).mask(missing | blank | boolean | forbidden)
    converted = pd.to_numeric(candidate, errors='coerce').to_numpy(dtype=float, na_value=np.nan)
    failed = ~(missing | blank | boolean) & (np.isnan(converted) | forbidden)
    nonfinite = ~(missing | blank | boolean | failed) & ~np.isfinite(converted)
    eligible = ~(missing | blank | boolean | failed | nonfinite)
    domain = np.zeros(len(s), dtype=bool)
    if minimum is not None:
        domain |= eligible & (converted < minimum)
    if maximum is not None:
        domain |= eligible & (converted > maximum)
    valid = eligible & ~domain
    masks = [missing, blank, boolean, failed, nonfinite, domain, valid]
    audit = {f'{k}_count': int(m.sum()) for k, m in zip(QUALITY, masks)}
    audit.update(source_count=len(s), coverage_pct=percentage(valid.sum(), len(s)),
                 partition_passed=sum(int(m.sum()) for m in masks) == len(s))
    return pd.Series(converted[valid], index=s.index[valid], name=s.name, dtype='float64'), audit


def clean_aligned(values, **bounds):
    valid, _ = prepare_numeric_series(values, **bounds)
    return valid.reindex(values.index)


def validate_ddof(ddof):
    if isinstance(ddof, bool) or not isinstance(ddof, (int, np.integer)) or ddof not in (0, 1):
        raise ValueError('ddof must be 0 (population) or 1 (sample)')


def describe_numeric_series(values, *, name, minimum=None, maximum=None,
                            ddof=DEFAULT_DDOF, allow_cv=True):
    """Linear quantiles; sample moments; no informative mode if all values unique.

    Empty sums are unavailable (financial empty subtotals are handled separately).
    Constant skewness/kurtosis are unavailable because standardized moments divide
    by zero. CV additionally requires nonnegative data and a positive mean.
    """
    validate_ddof(ddof)
    v, audit = prepare_numeric_series(values, minimum=minimum, maximum=maximum)
    n = len(v)
    fields = ['sum', 'mean', 'median', 'minimum', 'maximum', 'range', 'variance',
              'std', 'q1', 'q3', 'iqr', 'skewness', 'excess_kurtosis', 'cv_pct']
    p = dict.fromkeys(fields, float('nan'))
    p.update({f'p{round(q * 100):02}': float('nan') for q in PERCENTILES})
    p.update(metric=name, **audit, ddof=ddof, modes=[], constant=False,
             zero_iqr=False, small_population=n < SMALL_GROUP_THRESHOLD,
             insufficient_variance=n <= ddof, mode_informative=False)
    if not n:
        return p
    mean = float(v.mean())
    p.update(sum=float(v.sum()), mean=mean, median=float(v.median()),
             minimum=float(v.min()), maximum=float(v.max()),
             range=float(v.max() - v.min()), constant=v.nunique() == 1)
    counts = v.value_counts()
    if counts.max() > 1:
        p['modes'] = sorted(counts.index[counts.eq(counts.max())].tolist())
        p['mode_informative'] = True
    for q in PERCENTILES:
        p[f'p{round(q * 100):02}'] = float(v.quantile(q, interpolation='linear'))
    p.update(q1=p['p25'], q3=p['p75'], iqr=p['p75'] - p['p25'])
    p['zero_iqr'] = p['iqr'] == 0
    if n > ddof:
        p.update(variance=float(v.var(ddof=ddof)), std=float(v.std(ddof=ddof)))
    if n >= 3 and not p['constant']:
        p['skewness'] = float(v.skew())
    if n >= 4 and not p['constant']:
        p['excess_kurtosis'] = float(v.kurt())
    if allow_cv and mean > 0 and v.ge(0).all() and np.isfinite(p['std']):
        p['cv_pct'] = p['std'] / mean * 100
    return p


def detect_iqr_outliers(values, *, multiplier=IQR_MULTIPLIER, minimum=None, maximum=None):
    if isinstance(multiplier, bool) or not np.isfinite(multiplier) or multiplier <= 0:
        raise ValueError('IQR multiplier must be positive and finite')
    s = values if isinstance(values, pd.Series) else pd.Series(values, dtype=object)
    p = describe_numeric_series(s, name='screen', minimum=minimum, maximum=maximum)
    v, _ = prepare_numeric_series(s, minimum=minimum, maximum=maximum)
    flags = pd.Series(pd.NA, index=s.index, dtype='boolean')
    diagnostic = 'insufficient_observations' if len(v) < 4 else ('zero_iqr' if p['zero_iqr'] else 'ok')
    lower, upper = p['q1'] - multiplier * p['iqr'], p['q3'] + multiplier * p['iqr']
    if diagnostic == 'ok':
        flags.loc[v.index] = v.lt(lower) | v.gt(upper)
    summary = dict(method='IQR', multiplier=multiplier, valid_count=len(v),
                   lower_fence=lower, upper_fence=upper, diagnostic=diagnostic,
                   evaluated_count=int(flags.count()), flagged_count=int(flags.sum()),
                   flagged_pct=percentage(flags.sum(), flags.count()))
    return flags, summary


def detect_zscore_outliers(values, *, threshold=ZSCORE_THRESHOLD, ddof=DEFAULT_DDOF,
                          minimum=None, maximum=None):
    validate_ddof(ddof)
    if isinstance(threshold, bool) or not np.isfinite(threshold) or threshold <= 0:
        raise ValueError('Z threshold must be positive and finite')
    s = values if isinstance(values, pd.Series) else pd.Series(values, dtype=object)
    v, _ = prepare_numeric_series(s, minimum=minimum, maximum=maximum)
    flags = pd.Series(pd.NA, index=s.index, dtype='boolean')
    scores = pd.Series(pd.NA, index=s.index, dtype='Float64')
    sd = float(v.std(ddof=ddof)) if len(v) > ddof else float('nan')
    diagnostic = ('insufficient_observations' if len(v) <= ddof else
                  'zero_standard_deviation' if sd == 0 else 'ok')
    if diagnostic == 'ok':
        scores.loc[v.index] = (v - v.mean()) / sd
        flags.loc[v.index] = scores.loc[v.index].abs().gt(threshold)
    return flags, dict(method='Z-score', threshold=threshold, ddof=ddof,
                       valid_count=len(v), std=sd, diagnostic=diagnostic,
                       evaluated_count=int(flags.count()), flagged_count=int(flags.sum()),
                       flagged_pct=percentage(flags.sum(), flags.count()), z_scores=scores)


def outlier_comparison(values, exposure=None, reviews=None, **bounds):
    """Both screens use the full valid distribution; sensitivity is never deletion."""
    a, ai = detect_iqr_outliers(values, **bounds)
    b, bi = detect_zscore_outliers(values, **bounds)
    both_evaluated = a.notna() & b.notna()
    af, bf = a.fillna(False), b.fillna(False)
    rows = []
    for method, flag, info in [('IQR', a, ai), ('Z-score', b, bi)]:
        mask = flag.fillna(False)
        row = {k: v for k, v in info.items() if k != 'z_scores'}
        row['flagged_source_pct'] = percentage(mask.sum(), len(values)) if flag.count() else np.nan
        row['flagged_value_mean'] = clean_aligned(values, **bounds).loc[mask].mean()
        if exposure is not None:
            e = clean_aligned(exposure, minimum=0)
            row['flagged_merchandise_value'] = float(e.loc[mask].sum()) if flag.count() else np.nan
            row['flagged_merchandise_pct'] = percentage(row['flagged_merchandise_value'], e.sum())
        if reviews is not None:
            row['flagged_orders_with_usable_reviews'] = int(clean_aligned(reviews, minimum=1, maximum=5).loc[mask].count())
        rows.append(row)
    return dict(flags=pd.DataFrame({'iqr': a, 'zscore': b}), summary=pd.DataFrame(rows),
                overlap=dict(both_evaluated=int(both_evaluated.sum()),
                             intersection=int((af & bf & both_evaluated).sum()),
                             iqr_only=int((af & ~bf & both_evaluated).sum()),
                             zscore_only=int((bf & ~af & both_evaluated).sum()),
                             union=int((af | bf).sum())),
                sensitivity=pd.DataFrame([
                    describe_numeric_series(values, name='all_valid', **bounds),
                    describe_numeric_series(values.loc[~af], name='excluding_IQR_flags', **bounds),
                    describe_numeric_series(values.loc[~bf], name='excluding_Z_flags', **bounds)]),
                sensitivity_note='If a method is unavailable its sensitivity population is unchanged.')


def analyze_numeric_relationship(df, x_column, y_column, *, min_pairs=MIN_CORRELATION_PAIRS):
    require(df, [x_column, y_column])
    if isinstance(min_pairs, bool) or not isinstance(min_pairs, int) or min_pairs < 2:
        raise ValueError('min_pairs must be an integer >= 2')
    x = clean_aligned(df[x_column])
    y = clean_aligned(df[y_column])
    mask = x.notna() & y.notna()
    x, y = x.loc[mask], y.loc[mask]
    result = dict(x_variable=x_column, y_variable=y_column, source_count=len(df),
                  valid_pair_count=len(x), pair_coverage_pct=percentage(len(x), len(df)),
                  covariance=np.nan, pearson_correlation=np.nan, spearman_correlation=np.nan,
                  diagnostic='insufficient_pairs')
    if len(x) < min_pairs:
        return result
    result['covariance'] = float(x.cov(y, ddof=1))
    if x.nunique() < 2 or y.nunique() < 2:
        result['diagnostic'] = 'constant_variable'
        return result
    result.update(pearson_correlation=float(x.corr(y)),
                  spearman_correlation=float(x.rank(method='average').corr(y.rank(method='average'))),
                  diagnostic='ok')
    return result


def build_correlation_matrices(df, columns, *, min_pairs=MIN_CORRELATION_PAIRS):
    if len(set(columns)) != len(columns):
        raise ValueError('Matrix columns must be distinct')
    require(df, columns)
    result = {k: pd.DataFrame(np.nan, index=columns, columns=columns)
              for k in ['pearson', 'spearman', 'pair_counts', 'pair_coverage']}
    for i, x in enumerate(columns):
        for y in columns[i:]:
            r = analyze_numeric_relationship(df, x, y, min_pairs=min_pairs)
            for k, value in [('pearson', r['pearson_correlation']), ('spearman', r['spearman_correlation']),
                             ('pair_counts', r['valid_pair_count']), ('pair_coverage', r['pair_coverage_pct'])]:
                result[k].loc[x, y] = result[k].loc[y, x] = value
    result['pair_counts'] = result['pair_counts'].astype('Int64')
    return result


def commercial_summary(items, key):
    """Aggregate item-level merchandise for synthetic or empty populations."""
    s = items.groupby(key, observed=True, dropna=False, as_index=False).agg(
        merchandise_value=('price', 'sum'), freight_charges=('freight_value', 'sum'),
        item_count=('order_id', 'size'), distinct_orders=('order_id', 'nunique'),
        average_item_price=('price', 'mean'))
    s['freight_to_price_pct'] = s.freight_charges / s.merchandise_value.where(s.merchandise_value.gt(0)) * 100
    return s


def category_table(items):
    rows = []
    for category, group in items.groupby('reporting_category', dropna=False, observed=True, sort=True):
        p = describe_numeric_series(group.price, name='price', minimum=0)
        rows.append(dict(reporting_category=category, item_count=len(group),
                         merchandise_value=float(group.price.sum()), freight_charges=float(group.freight_value.sum()),
                         mean_price=p['mean'], median_price=p['median'], std_price=p['std'], p90_price=p['p90'],
                         median_freight=float(group.freight_value.median()),
                         freight_to_price_pct=percentage(group.freight_value.sum(), group.price.sum()),
                         small_population=len(group) < SMALL_GROUP_THRESHOLD))
    return pd.DataFrame(rows, columns=['reporting_category', 'item_count', 'merchandise_value',
        'freight_charges', 'mean_price', 'median_price', 'std_price', 'p90_price', 'median_freight',
        'freight_to_price_pct', 'small_population'])


def analyze_item_statistics(items):
    d = items.copy()
    d['price'] = clean_aligned(d.price, minimum=0)
    d['freight_value'] = clean_aligned(d.freight_value, minimum=0)
    d['reporting_category'] = text_values(optional_column(d, 'reporting_category')).fillna('Unknown category')
    d['combined_item_value'] = d.price + d.freight_value
    d['freight_to_price_pct'] = d.freight_value / d.price.where(d.price.gt(0)) * 100
    metrics = ['price', 'freight_value', 'combined_item_value', 'freight_to_price_pct']
    matrix_columns = ['price', 'freight_value'] + [c for c in ['product_weight_g', 'product_length_cm',
                                  'product_height_cm', 'product_width_cm'] if c in d]
    for c in matrix_columns[2:]:
        d[c] = clean_aligned(d[c], minimum=0)
    return dict(data=d, profiles=pd.DataFrame([describe_numeric_series(d[c], name=c, minimum=0) for c in metrics]),
                categories=category_table(d), marketplace_freight_ratio_pct=percentage(d.freight_value.sum(), d.price.sum()),
                mean_item_freight_ratio_pct=d.freight_to_price_pct.mean(),
                outliers=outlier_comparison(d.price, d.price, minimum=0),
                matrices=build_correlation_matrices(d, matrix_columns))


def concentration_table(summary):
    ranked = summary.sort_values(['merchandise_value', 'seller_id'], ascending=[False, True])
    total = float(ranked.merchandise_value.sum())
    rows = []
    for q in [1, 5, 10, 20]:
        k = ceil(len(ranked) * q / 100)
        rows.append(dict(top_pct=q, seller_count=k,
                         merchandise_share_pct=percentage(ranked.merchandise_value.iloc[:k].sum(), total)))
    target = int(np.searchsorted(ranked.merchandise_value.cumsum().to_numpy(), .8 * total) + 1) if total > 0 else None
    return pd.DataFrame(rows), target


def analyze_seller_statistics(items, seller_summary):
    s = seller_summary.copy()
    key_check(s, ['seller_id'])
    cols = ['merchandise_value', 'item_count', 'distinct_orders', 'average_item_price', 'freight_to_price_pct']
    require(s, cols + ['freight_charges'])
    profiles = pd.DataFrame([describe_numeric_series(s[c], name=c, minimum=0) for c in cols])
    s['small_population'] = s.item_count.lt(SMALL_GROUP_THRESHOLD)
    concentration, target = concentration_table(s)
    weighted = float(np.average(s.average_item_price, weights=s.item_count)) if len(s) and s.item_count.sum() > 0 else np.nan
    category_concentration = []
    d = items.copy()
    d['reporting_category'] = text_values(optional_column(d, 'reporting_category')).fillna('Unknown category')
    for category, g in d.groupby('reporting_category', observed=True, sort=True):
        table, count = concentration_table(commercial_summary(g, 'seller_id'))
        table['reporting_category'] = category
        table['sellers_to_80_pct'] = count
        category_concentration.append(table)
    return dict(summary=s, profiles=profiles, concentration=concentration, sellers_to_80_pct=target,
                category_concentration=pd.concat(category_concentration, ignore_index=True) if category_concentration else pd.DataFrame(),
                unweighted_seller_average=float(s.average_item_price.mean()), weighted_item_average=weighted,
                weighted_minus_unweighted=weighted - float(s.average_item_price.mean()),
                freight_outliers=outlier_comparison(s.freight_to_price_pct, minimum=0),
                matrices=build_correlation_matrices(s, cols))


def grouped_delivery(df, group_column):
    rows = []
    for group, part in df.groupby(group_column, dropna=False, observed=True, sort=True):
        for metric in ['delivery_days', 'average_review_score']:
            p = describe_numeric_series(part[metric], name=metric, minimum=1 if metric == 'average_review_score' else 0,
                                        maximum=5 if metric == 'average_review_score' else None,
                                        allow_cv=metric != 'average_review_score')
            rows.append(dict(group=group, **p))
    return pd.DataFrame(rows)


def analyze_delivery_statistics(orders, items):
    key_check(orders, ['order_id'])
    d = orders.loc[orders.order_status.eq('delivered').fillna(False)].copy()
    for c in DURATIONS + ['average_review_score']:
        d[c] = clean_aligned(optional_column(d, c), minimum=None if c == 'delivery_variance_days' else
                            1 if c == 'average_review_score' else 0, maximum=5 if c == 'average_review_score' else None)
    profiles = []
    # First four intervals retain the upstream metric-specific all-status population.
    for c in DURATIONS:
        population = d if c in ['delivery_days', 'delivery_variance_days'] else orders
        profiles.append(dict(population='delivered_orders' if population is d else 'all_source_orders',
            **describe_numeric_series(optional_column(population, c), name=c,
                minimum=None if c == 'delivery_variance_days' else 0, allow_cv=c != 'delivery_variance_days')))
    d['punctuality_group'] = 'Unknown'
    d.loc[d.delivery_variance_days.le(0), 'punctuality_group'] = 'On time'
    d.loc[d.delivery_variance_days.gt(0), 'punctuality_group'] = 'Late'
    d['delay_group'] = pd.cut(d.delivery_variance_days, [-np.inf, 0, 3, 7, np.inf],
                             labels=['On time or early', '1-3 days late', '4-7 days late', '8+ days late']).astype('string').fillna('Unknown')
    d['state_group'] = text_values(optional_column(d, 'customer_state')).fillna('Unknown')
    links = items[['order_id', 'seller_id']].copy()
    links['seller_id'] = text_values(links.seller_id)
    counts = links.groupby('order_id').seller_id.nunique()
    incomplete = links.assign(missing=links.seller_id.isna()).groupby('order_id').missing.any()
    d['known_seller_count'] = d.order_id.map(counts).fillna(0).astype('Int64')
    d['seller_identity_complete'] = ~d.order_id.map(incomplete).astype('boolean').fillna(True)
    d['seller_group'] = 'Unknown seller attribution'
    d.loc[d.known_seller_count.eq(1) & d.seller_identity_complete, 'seller_group'] = 'Single seller'
    d.loc[d.known_seller_count.gt(1), 'seller_group'] = 'Multiple sellers'
    seller_lookup = links.dropna(subset=['seller_id']).drop_duplicates('order_id').set_index('order_id').seller_id
    d['associated_seller_id'] = d.order_id.map(seller_lookup).where(d.seller_group.eq('Single seller'))
    on = d.loc[d.punctuality_group.eq('On time'), 'average_review_score'].dropna()
    late = d.loc[d.punctuality_group.eq('Late'), 'average_review_score'].dropna()
    effect = np.nan
    if len(on) >= 2 and len(late) >= 2:
        pooled = np.sqrt(((len(on)-1)*on.var(ddof=1) + (len(late)-1)*late.var(ddof=1)) / (len(on)+len(late)-2))
        if pooled > 0:
            effect = float((on.mean()-late.mean()) / pooled)
    cols = ['delivery_days', 'delivery_variance_days', 'average_review_score', 'item_merchandise_subtotal']
    d['item_merchandise_subtotal'] = clean_aligned(optional_column(d, 'item_merchandise_subtotal'), minimum=0)
    clean_review = optional_column(d, 'review_identity_issue').eq(False).fillna(False)
    return dict(data=d, profiles=pd.DataFrame(profiles), delivered_orders=len(d),
                punctuality=grouped_delivery(d, 'punctuality_group'), delay_segments=grouped_delivery(d, 'delay_group'),
                states=grouped_delivery(d, 'state_group'), seller_groups=grouped_delivery(d, 'seller_group'),
                single_seller=grouped_delivery(d.loc[d.seller_group.eq('Single seller')], 'associated_seller_id'),
                seller_partition=d.seller_group.value_counts().to_dict(),
                standardized_mean_difference=effect, effect_direction='on_time_minus_late',
                outliers=outlier_comparison(d.delivery_days, d.item_merchandise_subtotal, d.average_review_score, minimum=0),
                matrices=build_correlation_matrices(d, cols),
                review_identity_sensitivity=build_correlation_matrices(d.loc[clean_review], cols),
                review_identity_sensitivity_orders=int(clean_review.sum()))


def analyze_rfm_statistics(rfm):
    key_check(rfm, ['customer_unique_id'])
    cols = ['recency_days', 'frequency', 'observed_monetary_subtotal', 'monetary_value']
    require(rfm, cols + ['monetary_coverage_complete'])
    d = rfm.copy()
    for c in cols:
        d[c] = clean_aligned(d[c], minimum=1 if c == 'frequency' else 0)
    # Counts and calendar-day recency must be integral.
    for c in ['frequency', 'recency_days']:
        d[c] = d[c].where(d[c].mod(1).eq(0))
    complete_money = rfm.monetary_coverage_complete.eq(True).fillna(False)
    d['monetary_value'] = d.monetary_value.where(complete_money)
    d['log_monetary'] = np.log1p(d.monetary_value)
    profiles = pd.DataFrame([describe_numeric_series(d[c], name=c, minimum=0,
                             allow_cv=c != 'log_monetary') for c in cols + ['log_monetary']])
    valid_frequency = d.frequency.dropna()
    completeness = pd.DataFrame({'valid_count': d[cols].count(),
                                  'coverage_pct': [percentage(d[c].count(), len(d)) for c in cols]})
    return dict(data=d, profiles=profiles, feature_completeness=completeness,
                frequency_counts=valid_frequency.value_counts().sort_index(),
                repeat_customers=int(valid_frequency.ge(2).sum()),
                repeat_purchase_pct=percentage(valid_frequency.ge(2).sum(), len(valid_frequency)),
                frequency_denominator=len(valid_frequency),
                modeling_complete_count=int(d[['recency_days', 'frequency', 'monetary_value']].notna().all(axis=1).sum()),
                matrices=build_correlation_matrices(d, ['recency_days', 'frequency', 'monetary_value', 'log_monetary']))


def load_statistical_inputs(observation_start=None, observation_end=None, snapshot_date=None):
    """Load reconciled item, order, seller, and customer populations.

    Full commercial history includes undated items. Explicit start/end selects
    dated purchases in [start,end); undated/outside rows are disclosed separately.
    RFM always uses [start,snapshot), not the whole commercial population.
    """
    from temporal_performance_analyzer import load_integrated_data, resolve_boundaries, build_temporal_analysis
    from seller_performance_analyzer import aggregate_seller_performance, aggregate_product_performance
    items, orders = load_integrated_data()
    start, end, snapshot = resolve_boundaries(orders, observation_start, observation_end, snapshot_date)
    temporal = build_temporal_analysis(items, orders, start, end, snapshot)
    if not temporal['reconciliation']['all_passed']:
        raise ValueError('Upstream temporal reconciliation failed')
    ti, to = temporal['temporal_items'], temporal['temporal_orders']
    focused = observation_start is not None or observation_end is not None
    i = ti.loc[ti.purchase_in_window].copy() if focused else ti.copy()
    o = to.loc[to.purchase_in_window].copy() if focused else to.copy()
    return dict(items=i, orders=o,
                seller_summary=aggregate_seller_performance(i) if len(i) else commercial_summary(i, 'seller_id'),
                product_summary=aggregate_product_performance(i) if len(i) else commercial_summary(i, 'product_id'),
                rfm=temporal['rfm'], rfm_population=temporal['rfm_audit']['population'],
                upstream_reconciliation=temporal['reconciliation'],
                observation_config=dict(population='focused_dated_purchase_window' if focused else 'full_eligible_history',
                    start=str(start), exclusive_end=str(end), rfm_exclusive_snapshot=str(snapshot),
                    coverage_confirmed=False, historical_item_count=len(ti), selected_item_count=len(i),
                    excluded_item_count=len(ti)-len(i),
                    excluded_merchandise=float(ti.price.sum()-i.price.sum()),
                    undated_item_count=int(ti.purchase_timestamp.isna().sum()),
                    rfm_policy='delivered, known customer, start <= purchase < snapshot',
                    durations_policy='metric-specific upstream validation; delivery/reviews: delivered orders'))


def validate_statistical_inputs(inputs):
    i, o, r = (inputs[k] for k in ['items', 'orders', 'rfm'])
    key_check(i, ['source_row_id'])
    key_check(i, ['order_id', 'order_item_id'])
    key_check(o, ['order_id'])
    key_check(r, ['customer_unique_id'])
    require(i, ['price', 'freight_value', 'seller_id', 'product_id'])
    require(o, ['order_status', 'customer_unique_id', 'item_merchandise_subtotal'])
    for c in ['price', 'freight_value']:
        _, a = prepare_numeric_series(i[c], minimum=0)
        if a['valid_count'] != len(i):
            raise ValueError(f'Upstream eligible financial population contains invalid {c}')
    if not i.order_id.isin(o.order_id).all():
        raise ValueError('Item references an order outside the selected order population')
    if 'upstream_reconciliation' in inputs and not inputs['upstream_reconciliation']['all_passed']:
        raise ValueError('Failed upstream reconciliation')


def _equal(a, b, tolerance=FINANCIAL_TOLERANCE):
    if pd.isna(a) or pd.isna(b):
        return bool(pd.isna(a) and pd.isna(b))
    return isclose(float(a), float(b), rel_tol=0, abs_tol=tolerance)


def _frames_equal(a, b):
    try:
        pd.testing.assert_frame_equal(a, b, check_exact=True)
        return True
    except AssertionError:
        return False


def _group_matches(items, table, key):
    expected = commercial_summary(items, key).set_index(key).sort_index()
    actual = table.set_index(key).sort_index()
    if not expected.index.equals(actual.index):
        return False
    return all(np.allclose(expected[c].to_numpy(dtype=float), actual[c].to_numpy(dtype=float),
                           atol=FINANCIAL_TOLERANCE if c != 'item_count' else 0, rtol=0, equal_nan=True)
               for c in ['merchandise_value', 'freight_charges', 'item_count'])


def reconcile_statistical_analysis(inputs, reports):
    """Independent group, identity, denominator and rule checks, not only totals."""
    i, o, r = inputs['items'], inputs['orders'], inputs['rfm']
    checks = {}
    checks['sources_unchanged'] = all(_frames_equal(inputs[k], v) for k, v in reports['_source_snapshots'].items())
    d = reports['items']['data']
    checks['item_identities'] = d[['source_row_id', 'order_id', 'order_item_id']].equals(i[['source_row_id', 'order_id', 'order_item_id']])
    checks['item_count'] = len(d) == len(i)
    for c in ['price', 'freight_value']:
        checks[c + '_preserved'] = np.array_equal(d[c].to_numpy(dtype=float), i[c].to_numpy(dtype=float))
    checks['category_groups'] = _group_matches(d, reports['items']['categories'], 'reporting_category')
    checks['seller_groups'] = _group_matches(i, reports['sellers']['summary'], 'seller_id')
    checks['product_groups'] = _group_matches(i, inputs['product_summary'], 'product_id')
    expected_order = o.order_id.map(i.groupby('order_id').price.sum())
    checks['order_subtotals'] = all(_equal(a, b) for a, b in zip(o.item_merchandise_subtotal, expected_order))
    expected_average = float(i.price.sum() / len(i)) if len(i) else np.nan
    checks['weighted_average'] = _equal(reports['sellers']['weighted_item_average'], expected_average, 1e-9)
    all_profiles = pd.concat([reports[k]['profiles'] for k in ['items', 'sellers', 'delivery', 'rfm']], ignore_index=True)
    checks['quality_partitions'] = bool(all_profiles[[f'{k}_count' for k in QUALITY]].sum(axis=1).eq(all_profiles.source_count).all())
    checks['statistical_ranges'] = all(p['minimum'] <= p['q1'] <= p['median'] <= p['q3'] <= p['maximum'] for p in all_profiles.to_dict('records') if p['valid_count'])
    checks['nonnegative_sd'] = bool(all_profiles['std'].dropna().ge(0).all())
    checks['matrix_rules'] = True
    for name in ['items', 'sellers', 'delivery', 'rfm']:
        matrices = reports[name]['matrices']
        source = reports[name]['data'] if name != 'sellers' else reports[name]['summary']
        for kind, matrix in matrices.items():
            array = matrix.to_numpy(dtype=float, na_value=np.nan)
            checks['matrix_rules'] &= bool(np.allclose(array, array.T, equal_nan=True))
            if kind in ['pearson', 'spearman']:
                checks['matrix_rules'] &= bool((np.abs(array[np.isfinite(array)]) <= 1 + 1e-12).all())
        for x in matrices['pair_counts'].index:
            for y in matrices['pair_counts'].columns:
                count = int((clean_aligned(source[x]).notna() & clean_aligned(source[y]).notna()).sum())
                checks['matrix_rules'] &= int(matrices['pair_counts'].loc[x, y]) == count
                checks['matrix_rules'] &= _equal(matrices['pair_coverage'].loc[x, y], percentage(count, len(source)), 1e-9)
    checks['outlier_rules'] = True
    for name, values in [('items', d.price), ('delivery', reports['delivery']['data'].delivery_days)]:
        flags = reports[name]['outliers']['flags']
        v, _ = prepare_numeric_series(values, minimum=0)
        for method in ['iqr', 'zscore']:
            f = flags[method]
            if method == 'iqr' and len(v) >= 4 and v.quantile(.75) > v.quantile(.25):
                lo, hi = v.quantile(.25)-1.5*(v.quantile(.75)-v.quantile(.25)), v.quantile(.75)+1.5*(v.quantile(.75)-v.quantile(.25))
                expected = v.lt(lo) | v.gt(hi)
            elif method == 'zscore' and len(v) > 1 and v.std(ddof=1) > 0:
                expected = ((v-v.mean())/v.std(ddof=1)).abs().gt(3)
            else:
                checks['outlier_rules'] &= bool(f.isna().all())
                continue
            checks['outlier_rules'] &= f.dropna().index.equals(v.index) and bool(np.array_equal(f.loc[v.index].to_numpy(dtype=bool), expected.to_numpy()))
    delivery = reports['delivery']['data']
    checks['seller_order_partition'] = len(delivery) == sum(reports['delivery']['seller_partition'].values()) and delivery.order_id.is_unique
    pop = inputs['rfm_population']
    expected = pop.groupby('customer_unique_id').agg(frequency=('order_id', 'nunique'), observed_monetary_subtotal=('item_merchandise_subtotal', lambda s: s.sum(min_count=1)))
    actual = r.set_index('customer_unique_id')
    checks['rfm_source_totals'] = set(actual.index) == set(expected.index) and all(
        actual.loc[k, 'frequency'] == expected.loc[k, 'frequency'] and _equal(actual.loc[k, 'observed_monetary_subtotal'], expected.loc[k, 'observed_monetary_subtotal']) for k in expected.index)
    checks['rfm_source_preserved'] = reports['rfm']['data'].customer_unique_id.equals(r.customer_unique_id)
    checks['incomplete_monetary_excluded'] = reports['rfm']['data'].loc[~r.monetary_coverage_complete.eq(True).fillna(False), 'monetary_value'].isna().all()
    return dict(checks={k: bool(v) for k, v in checks.items()}, all_passed=all(checks.values()))


def build_statistical_analysis(inputs):
    validate_statistical_inputs(inputs)
    snapshots = {k: v.copy(deep=True) for k, v in inputs.items() if isinstance(v, pd.DataFrame)}
    reports = dict(observation_config=deepcopy(inputs.get('observation_config', {})), _source_snapshots=snapshots)
    reports['items'] = analyze_item_statistics(inputs['items'])
    reports['sellers'] = analyze_seller_statistics(inputs['items'], inputs['seller_summary'])
    reports['delivery'] = analyze_delivery_statistics(inputs['orders'], inputs['items'])
    reports['rfm'] = analyze_rfm_statistics(inputs['rfm'])
    relationships = []
    specifications = {
        'items': [('price', 'freight_value'), ('product_weight_g', 'freight_value')],
        'sellers': [('merchandise_value', 'distinct_orders')],
        'delivery': [('delivery_days', 'average_review_score'), ('delivery_variance_days', 'average_review_score')],
        'rfm': [('recency_days', 'monetary_value'), ('frequency', 'monetary_value')],
    }
    for grain, pairs in specifications.items():
        frame = reports[grain]['summary' if grain == 'sellers' else 'data']
        for x, y in pairs:
            if x in frame and y in frame:
                relationships.append(dict(grain=grain, population='primary', **analyze_numeric_relationship(frame, x, y)))
                if grain == 'delivery':
                    selected = frame.loc[optional_column(frame, 'review_identity_issue').eq(False).fillna(False)]
                    relationships.append(dict(grain=grain, population='review_identity_clear', **analyze_numeric_relationship(selected, x, y)))
            else:
                relationships.append(dict(grain=grain, x_variable=x, y_variable=y, diagnostic='source_column_unavailable'))
    reports['relationships'] = pd.DataFrame(relationships)
    reports['reconciliation'] = reconcile_statistical_analysis(inputs, reports)
    if not reports['reconciliation']['all_passed']:
        raise ValueError('Statistical reconciliation failed: ' + ', '.join(k for k, v in reports['reconciliation']['checks'].items() if not v))
    return reports


def format_table(df, digits=4):
    display = df.copy()
    cols = display.select_dtypes(include=['floating']).columns
    display[cols] = display[cols].round(digits)
    return display.to_string()


def print_statistical_report(results):
    print('DESCRIPTIVE STATISTICAL PERFORMANCE REPORT')
    print(f'Python {sys.version.split()[0]} | pandas {pd.__version__} | NumPy {np.__version__}')
    print('NaN and <NA> denote missing or undefined values. Currency amounts represent recorded merchandise or freight.')
    def emit(value, path):
        if isinstance(value, dict):
            for k, v in value.items():
                if k not in ['data', 'summary_hidden', '_source_snapshots', 'flags']:
                    emit(v, path + '/' + k)
        elif isinstance(value, pd.DataFrame):
            print('\n' + path + '\n' + format_table(value))
        elif isinstance(value, pd.Series):
            print('\n' + path + '\n' + value.to_string())
        else:
            print(f'{path}: {value}')
    emit(results, 'analysis')
    print('\nINTERPRETATION: Screening flags identify observations for review. '
          'Correlations and standardized mean differences describe the observed data. '
          f'The small-group threshold is {SMALL_GROUP_THRESHOLD} observations. '
          'Outlier screening uses the configured IQR and Z-score thresholds. '
          'RFM summarizes observed purchase history within the reporting window. '
          'Assess coverage before generalizing beyond eligible observations.')


def build_test_inputs():
    """Construct synthetic inputs for regression tests and sample reports."""
    items = pd.DataFrame(dict(source_row_id=range(8),
        order_id=['A001', 'A001', 'A002', 'A003', 'A004', 'A005', 'A006', 'A007'],
        order_item_id=[1, 2, 1, 1, 1, 1, 1, 1],
        product_id=['P001', 'P002', 'P001', 'P003', 'P004', 'P002', 'P003', 'P005'],
        seller_id=['S001', 'S002', 'S001', 'S002', 'S003', 'S001', 'S002', 'S003'],
        reporting_category=['books', 'electronics', 'books', 'books', 'electronics', 'electronics', 'books', 'Unknown category'],
        price=[10, 20, 20, 30, 150, 40, 50, 60], freight_value=[1, 2, 2, 3, 15, 4, 5, 6]))
    orders = pd.DataFrame(dict(order_id=[f'A00{k}' for k in range(1, 8)],
        customer_unique_id=['U001', 'U002', 'U001', 'U003', 'U002', 'U004', 'U005'],
        order_status=['delivered']*6+['canceled'], delivery_days=[2., 3., 4., 5., 20., np.nan, np.nan],
        delivery_variance_days=[-2, 0, 1, 3, 10, np.nan, np.nan],
        on_time_delivery=pd.Series([True, True, False, False, False, pd.NA, pd.NA], dtype='boolean'),
        average_review_score=[5, 4, 4, 3, 1, 5, np.nan], item_merchandise_subtotal=[30, 20, 30, 150, 40, 50, 60],
        review_identity_issue=[False]*7, customer_state=['SP', 'SP', 'RJ', 'RJ', 'MG', 'SP', 'RJ']))
    rfm = pd.DataFrame(dict(customer_unique_id=['U001', 'U002', 'U003', 'U004'],
        recency_days=[80, 57, 70, 47], frequency=[2, 2, 1, 1],
        observed_monetary_subtotal=[60, 60, 150, 50], monetary_value=[60, 60, 150, 50], monetary_coverage_complete=[True]*4))
    return dict(items=items, orders=orders, seller_summary=commercial_summary(items, 'seller_id'),
        product_summary=commercial_summary(items, 'product_id'), rfm=rfm,
        rfm_population=orders.iloc[:6].copy(), observation_config={'population': 'synthetic_fixture'})


def simulate_delivery_sensitivity(long_delivery=24):
    """Evaluate how an extreme synthetic delivery affects the reported statistics."""
    source = pd.DataFrame(dict(order_id=[f'A00{k}' for k in range(1, 7)],
        delivery_days=[2, 4, 4, 6, long_delivery, np.nan], review_score=[5, 4, 4, 3, 1, 5],
        merchandise_value=[100, 200, 300, 400, 500, 600]))
    original = source.copy(deep=True)
    profile = describe_numeric_series(source.delivery_days, name='delivery_days', minimum=0)
    screening = outlier_comparison(source.delivery_days, source.merchandise_value, source.review_score, minimum=0)
    pairs = source.assign(delivery_days=clean_aligned(source.delivery_days, minimum=0),
                          review_score=clean_aligned(source.review_score, minimum=1, maximum=5))
    relationship = analyze_numeric_relationship(pairs, 'delivery_days', 'review_score')
    pd.testing.assert_frame_equal(source, original)
    return dict(profile=profile, outliers=screening, relationship=relationship,
                original_merchandise=float(source.merchandise_value.sum()), source_unchanged=True)


class StatisticalTests(unittest.TestCase):
    """Verify statistical results and regression cases against fixed inputs."""

    def setUp(self):
        self.inputs = build_test_inputs()

    def profile(self, values, **kwargs):
        return describe_numeric_series(values, name='test', **kwargs)

    def test_01_valid_numeric(self):
        v, a = prepare_numeric_series(pd.Series([1, '2', 3.5], index=['a', 'b', 'c']))
        self.assertEqual(v.tolist(), [1., 2., 3.5])
        self.assertEqual(v.index.tolist(), ['a', 'b', 'c'])
        self.assertEqual(a['coverage_pct'], 100)

    def test_02_missing(self):
        _, a = prepare_numeric_series(pd.Series([None, pd.NA, np.nan], dtype=object))
        self.assertEqual(a['original_missing_count'], 3)
        self.assertEqual(a['failed_conversion_count'], 0)

    def test_03_blank_and_invalid(self):
        _, a = prepare_numeric_series(pd.Series(['', '  ', 'invalid', '5'], dtype='string'))
        self.assertEqual((a['blank_count'], a['failed_conversion_count'], a['valid_count']), (2, 1, 1))

    def test_04_nonfinite(self):
        v, a = prepare_numeric_series([np.inf, -np.inf, 'inf', 5])
        self.assertEqual(a['nonfinite_count'], 3)
        self.assertEqual(v.tolist(), [5])

    def test_05_domains(self):
        v, a = prepare_numeric_series([-1, 0, 1, 5, 6], minimum=1, maximum=5)
        self.assertEqual(v.tolist(), [1, 5])
        self.assertEqual(a['domain_invalid_count'], 3)
        self.assertEqual(len(prepare_numeric_series([-2, 0, 3])[0]), 3)

    def test_06_quality_partition_and_booleans(self):
        _, a = prepare_numeric_series([None, ' ', 'bad', np.inf, -1, True, np.bool_(False), 3], minimum=0)
        self.assertEqual(a['boolean_count'], 2)
        self.assertEqual(sum(a[k+'_count'] for k in QUALITY), 8)
        self.assertTrue(a['partition_passed'])

    def test_07_central_tendency(self):
        p = self.profile(self.inputs['items'].price)
        self.assertEqual((p['sum'], p['mean'], p['median'], p['modes']), (380, 47.5, 35, [20]))
        self.assertEqual(self.profile([1, 1, 2, 2, 3])['modes'], [1, 2])
        self.assertEqual(self.profile([1, 2, 3])['modes'], [])

    def test_08_variance_conventions(self):
        self.assertEqual(self.profile([2, 4, 6])['variance'], 4)
        self.assertAlmostEqual(self.profile([2, 4, 6], ddof=0)['variance'], 8/3)
        self.assertAlmostEqual(self.profile(self.inputs['items'].price)['variance'], 1992.857142857143)

    def test_09_quantiles(self):
        p = self.profile(self.inputs['items'].price)
        self.assertEqual((p['q1'], p['q3'], p['iqr']), (20, 52.5, 32.5))
        self.assertAlmostEqual(self.profile([2, 3, 4, 5, 20])['p90'], 14)

    def test_10_constant(self):
        p = self.profile([1]*5)
        self.assertEqual(p['std'], 0)
        self.assertTrue(p['constant'] and p['zero_iqr'])
        self.assertTrue(np.isnan(p['skewness']))

    def test_11_empty_string_series(self):
        for dtype in ['string', 'Float64', 'Int64', object]:
            with self.subTest(dtype=dtype):
                p = self.profile(pd.Series([], dtype=dtype))
                self.assertEqual(p['valid_count'], 0)
                self.assertTrue(np.isnan(p['mean']) and np.isnan(p['sum']))

    def test_12_singleton(self):
        p = self.profile([4])
        self.assertEqual(p['mean'], 4)
        self.assertTrue(np.isnan(p['std']))
        self.assertEqual(self.profile([4], ddof=0)['std'], 0)

    def test_13_cv(self):
        self.assertEqual(self.profile([100, 200, 300])['cv_pct'], 50)

    def test_14_cv_unsuitable(self):
        for values, options in [([0, 0], {}), ([-1, 3], {}), ([1, 2, 3], {'allow_cv': False})]:
            self.assertTrue(np.isnan(self.profile(values, **options)['cv_pct']))

    def test_15_iqr(self):
        flags, meta = detect_iqr_outliers(self.inputs['items'].price)
        self.assertEqual(flags[flags].index.tolist(), [4])
        self.assertEqual((meta['lower_fence'], meta['upper_fence']), (-28.75, 101.25))
        self.assertEqual(str(flags.dtype), 'boolean')

    def test_16_zero_iqr_and_small_n(self):
        f, m = detect_iqr_outliers(pd.Series([1]*8+[2, 3]))
        self.assertTrue(f.isna().all())
        self.assertEqual(m['diagnostic'], 'zero_iqr')
        self.assertEqual(detect_iqr_outliers([1, 2, 100])[1]['diagnostic'], 'insufficient_observations')

    def test_17_zscores(self):
        f, m = detect_zscore_outliers(self.inputs['items'].price)
        self.assertEqual(f.sum(), 0)
        self.assertAlmostEqual(m['z_scores'].iloc[4], (150-47.5)/np.sqrt(1992.857142857143))
        self.assertTrue(detect_zscore_outliers([1]*4)[0].isna().all())

    def test_18_overlap_and_exposure(self):
        r = outlier_comparison(pd.Series(list(range(20))+[1000]), pd.Series(list(range(20))+[1000]))
        self.assertEqual(r['overlap']['intersection'], 1)
        self.assertEqual(r['overlap']['union'], 1)
        r = outlier_comparison(self.inputs['items'].price, self.inputs['items'].price)
        self.assertEqual(r['summary'].iloc[0].flagged_merchandise_value, 150)
        self.assertAlmostEqual(r['summary'].iloc[0].flagged_merchandise_pct, 150/380*100)

    def test_19_weighted_average(self):
        r = analyze_seller_statistics(self.inputs['items'], self.inputs['seller_summary'])
        self.assertEqual(r['weighted_item_average'], 47.5)
        self.assertAlmostEqual(r['unweighted_seller_average'], 53.88888888888889)
        self.assertEqual(r['sellers_to_80_pct'], 2)

    def test_20_pearson_covariance(self):
        r = analyze_numeric_relationship(pd.DataFrame({'x': [100, 200, 300], 'y': [10, 20, 30]}), 'x', 'y')
        self.assertEqual(r['covariance'], 1000)
        self.assertAlmostEqual(r['pearson_correlation'], 1)

    def test_21_spearman_ties(self):
        df = pd.DataFrame({'x': [2, 3, 4, 5, 20], 'y': [5, 4, 4, 3, 1]})
        r = analyze_numeric_relationship(df, 'x', 'y')
        self.assertAlmostEqual(r['spearman_correlation'], -0.9746794344808964)
        # Compare with a direct calculation from centered cross-products.
        self.assertAlmostEqual(r['pearson_correlation'], -42.6 / np.sqrt(222.8 * 9.2))

    def test_22_complete_pairs_and_constant(self):
        df = pd.DataFrame({'x': [1, 2, 3, 4], 'y': [10, None, 30, 40]})
        r = analyze_numeric_relationship(df, 'x', 'y')
        self.assertEqual((r['valid_pair_count'], r['pair_coverage_pct']), (3, 75))
        df['x'] = 1
        self.assertTrue(np.isnan(analyze_numeric_relationship(df, 'x', 'y')['pearson_correlation']))
        self.assertEqual(analyze_numeric_relationship(df.iloc[:2], 'x', 'y')['diagnostic'], 'insufficient_pairs')

    def test_23_multiseller_attribution(self):
        r = analyze_delivery_statistics(self.inputs['orders'], self.inputs['items'])
        self.assertEqual(r['seller_partition'], {'Single seller': 5, 'Multiple sellers': 1})
        self.assertEqual(r['delivered_orders'], 6)
        self.assertEqual(r['data'].order_id.nunique(), 6)

    def test_24_rfm_completeness(self):
        rfm = self.inputs['rfm'].copy()
        rfm.loc[0, 'monetary_coverage_complete'] = False
        r = analyze_rfm_statistics(rfm)
        self.assertTrue(pd.isna(r['data'].loc[0, 'log_monetary']))
        self.assertEqual(r['modeling_complete_count'], 3)
        self.assertEqual(r['repeat_purchase_pct'], 50)
        self.assertAlmostEqual(r['data'].loc[1, 'log_monetary'], np.log(61))
        self.assertEqual(rfm.loc[0, 'monetary_value'], 60)

    def test_25_financial_source_reconciliation(self):
        r = build_statistical_analysis(self.inputs)
        self.assertTrue(r['reconciliation']['all_passed'])
        self.assertEqual(r['items']['data'].price.sum(), 380)
        self.assertEqual(r['items']['data'].freight_value.sum(), 38)
        r['sellers']['summary'].loc[0, 'merchandise_value'] += 10
        r['sellers']['summary'].loc[1, 'merchandise_value'] -= 10
        self.assertFalse(reconcile_statistical_analysis(self.inputs, r)['checks']['seller_groups'])

    def test_26_nullable_dtypes(self):
        for dtype in ['Float64', 'Int64', 'string']:
            p = self.profile(pd.Series([1, 2, pd.NA], dtype=dtype))
            self.assertEqual((p['valid_count'], p['mean']), (2, 1.5))
        self.assertEqual(prepare_numeric_series(pd.Series([True, pd.NA], dtype='boolean'))[1]['boolean_count'], 1)

    def test_27_rounding_mixed_frame(self):
        df = pd.DataFrame({'value': pd.Series([1.23456], dtype='Float64'), 'date': pd.to_datetime(['2018-01-01']),
                           'period': pd.period_range('2018-01', periods=1, freq='M'), 'flag': pd.Series([True], dtype='boolean')})
        before = df.copy(deep=True)
        self.assertIn('1.2346', format_table(df))
        pd.testing.assert_frame_equal(df, before)

    def test_28_empty_pipeline(self):
        for k, v in self.inputs.items():
            if isinstance(v, pd.DataFrame):
                self.inputs[k] = v.iloc[:0].copy()
        r = build_statistical_analysis(self.inputs)
        self.assertTrue(r['reconciliation']['all_passed'])

    def test_29_domain_relationships(self):
        self.inputs['orders'].loc[0, 'average_review_score'] = 6
        r = analyze_delivery_statistics(self.inputs['orders'], self.inputs['items'])
        self.assertEqual(r['matrices']['pair_counts'].loc['delivery_days', 'average_review_score'], 4)

    def test_30_rank_after_pair_selection(self):
        df = pd.DataFrame({'x': [1, 2, 3, 4, 5], 'y': [10, None, 20, 20, 30]})
        r = analyze_numeric_relationship(df, 'x', 'y')
        self.assertAlmostEqual(r['spearman_correlation'], 0.9486832980505138)

    def test_31_zero_prices(self):
        i = self.inputs['items'].copy()
        i['price'] = 0
        r = analyze_item_statistics(i)
        self.assertTrue(np.isnan(r['marketplace_freight_ratio_pct']))
        self.assertTrue(r['data'].freight_to_price_pct.isna().all())
        s = analyze_seller_statistics(i, commercial_summary(i, 'seller_id'))
        self.assertIsNone(s['sellers_to_80_pct'])

    def test_32_unknown_categories(self):
        i = self.inputs['items'].copy()
        i.loc[0, 'reporting_category'] = None
        r = analyze_item_statistics(i)
        unknown = r['categories'].set_index('reporting_category').loc['Unknown category']
        self.assertEqual(unknown.merchandise_value, 70)
        self.assertEqual(r['categories'].merchandise_value.sum(), 380)

    def test_33_bad_parameters(self):
        with self.assertRaises(ValueError): self.profile([1, 2], ddof=-1)
        with self.assertRaises(ValueError): detect_iqr_outliers([1, 2], multiplier=0)
        with self.assertRaises(ValueError): detect_zscore_outliers([1, 2], threshold=np.inf)
        with self.assertRaises(ValueError): prepare_numeric_series([1], minimum=3, maximum=2)
        with self.assertRaises(ValueError): analyze_numeric_relationship(pd.DataFrame({'x': [1]}), 'x', 'x', min_pairs=1)

    def test_34_duplicate_identities(self):
        i = self.inputs['items']
        self.inputs['items'] = pd.concat([i, i.iloc[:1]], ignore_index=True)
        with self.assertRaises(ValueError): build_statistical_analysis(self.inputs)
        with self.assertRaises(ValueError): prepare_numeric_series(pd.Series([1, 2], index=['a', 'a']))

    def test_35_matrices(self):
        df = pd.DataFrame({'x': [1, 2, 3, None], 'y': [3, 2, 1, 9], 'z': [1]*4})
        m = build_correlation_matrices(df, ['x', 'y', 'z'])
        self.assertEqual(m['pair_counts'].loc['x', 'y'], 3)
        self.assertEqual(m['pair_coverage'].loc['x', 'y'], 75)
        self.assertTrue(np.isnan(m['pearson'].loc['z', 'z']))
        self.assertAlmostEqual(m['pearson'].loc['x', 'y'], -1)

    def test_36_review_identity_sensitivity(self):
        self.inputs['orders'].loc[0, 'review_identity_issue'] = True
        r = analyze_delivery_statistics(self.inputs['orders'], self.inputs['items'])
        self.assertEqual(r['review_identity_sensitivity']['pair_counts'].loc['delivery_days', 'average_review_score'], 4)
        self.assertEqual(r['matrices']['pair_counts'].loc['delivery_days', 'average_review_score'], 5)

    def test_37_delivery_expected(self):
        r = analyze_delivery_statistics(self.inputs['orders'], self.inputs['items'])
        p = r['profiles'].set_index('metric').loc['delivery_days']
        self.assertEqual(p['mean'], 6.8)
        self.assertAlmostEqual(p['coverage_pct'], 100*5/6)
        self.assertEqual(r['outliers']['sensitivity'].iloc[1]['mean'], 3.5)
        reviews = r['punctuality'].query("metric == 'average_review_score'").set_index('group')
        self.assertEqual(reviews.loc['On time', 'mean'], 4.5)
        self.assertAlmostEqual(reviews.loc['Late', 'mean'], 8/3)

    def test_38_delivery_sensitivity(self):
        r = simulate_delivery_sensitivity()
        self.assertEqual((r['profile']['mean'], r['profile']['median'], r['profile']['modes']), (8, 4, [4]))
        self.assertEqual(r['profile']['std'], np.sqrt(82))
        self.assertEqual(r['outliers']['summary'].iloc[0].flagged_merchandise_value, 500)
        self.assertEqual(r['original_merchandise'], 2100)
        self.assertEqual(r['relationship']['valid_pair_count'], 5)
        self.assertEqual(simulate_delivery_sensitivity(60)['profile']['median'], 4)
        self.assertAlmostEqual(simulate_delivery_sensitivity(60)['relationship']['spearman_correlation'], -1)

    def test_39_ineligible_flags(self):
        s = pd.Series([1, 2, 3, 4, 100, None, -1], index=list('abcdefg'))
        f, _ = detect_iqr_outliers(s, minimum=0)
        self.assertTrue(pd.isna(f['f']) and pd.isna(f['g']))
        self.assertTrue(f['e'])

    def test_40_source_mutation_detection(self):
        r = build_statistical_analysis(self.inputs)
        self.inputs['orders'].loc[0, 'customer_state'] = 'MG'
        self.assertFalse(reconcile_statistical_analysis(self.inputs, r)['checks']['sources_unchanged'])

    def test_41_missing_seller_not_single(self):
        self.inputs['items'].loc[0, 'seller_id'] = None
        r = analyze_delivery_statistics(self.inputs['orders'], self.inputs['items'])
        self.assertEqual(r['data'].set_index('order_id').loc['A001', 'seller_group'], 'Unknown seller attribution')

    def test_42_reject_nonfinancial_upstream_values(self):
        self.inputs['items']['price'] = self.inputs['items'].price.astype(object)
        self.inputs['items'].loc[0, 'price'] = True
        with self.assertRaises(ValueError): build_statistical_analysis(self.inputs)

    def test_43_complex_and_temporal_rejected(self):
        v, a = prepare_numeric_series([1+2j, pd.Timestamp('2018-01-01'), 3])
        self.assertEqual(v.tolist(), [3])
        self.assertEqual(a['failed_conversion_count'], 2)

    def test_44_missing_lifecycle_columns(self):
        r = analyze_delivery_statistics(self.inputs['orders'], self.inputs['items'])
        p = r['profiles'].set_index('metric').loc['approval_hours']
        self.assertEqual(p['valid_count'], 0)
        self.assertEqual(p['source_count'], 7)
        self.assertTrue(np.isnan(p['mean']))


def run_statistical_tests():
    print(f'Python {sys.version.split()[0]} | pandas {pd.__version__} | NumPy {np.__version__}', flush=True)
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(StatisticalTests))
    if not result.wasSuccessful():
        raise SystemExit(1)
    print(f'All {result.testsRun} statistical tests passed.')


def main(observation_start=None, observation_end=None, snapshot_date=None):
    print_statistical_report(build_statistical_analysis(load_statistical_inputs(observation_start, observation_end, snapshot_date)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--test', action='store_true', help='Run synthetic tests without upstream modules or CSVs')
    mode.add_argument('--demo', action='store_true', help='Generate a report from synthetic inputs')
    mode.add_argument('--delivery-sensitivity', action='store_true', help='Report sensitivity to extreme synthetic delivery durations')
    parser.add_argument('--start')
    parser.add_argument('--end')
    parser.add_argument('--snapshot')
    args = parser.parse_args()
    if args.test:
        run_statistical_tests()
    elif args.demo:
        print_statistical_report(build_statistical_analysis(build_test_inputs()))
    elif args.delivery_sensitivity:
        for duration in [24, 60]:
            print(f'\nSYNTHETIC DELIVERY SENSITIVITY: extreme duration = {duration} days')
            print_statistical_report(simulate_delivery_sensitivity(duration))
    else:
        main(args.start, args.end, args.snapshot)