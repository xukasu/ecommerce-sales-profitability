"""Summarize delivered-order outcomes and standardize late rates by customer state."""

from __future__ import annotations

from math import isclose
from operator import index

import numpy as np
import pandas as pd


UNKNOWN_STATE = "Unknown"
COUNT_FIELDS = (
    "delivered_orders",
    "punctuality_eligible_orders",
    "late_orders",
    "usable_durations",
    "reviewed_orders",
    "paired_duration_review_orders",
)
DIMENSIONS = {
    "order_id",
    "purchase_timestamp",
    "order_status",
    "on_time_delivery",
    "delivery_days",
    "average_review_score",
    "customer_state",
}


def _comparison_months(baseline_month, comparison_month):
    baseline = pd.Period(baseline_month, freq="M")
    comparison = pd.Period(comparison_month, freq="M")
    if pd.isna(baseline) or pd.isna(comparison) or baseline >= comparison:
        raise ValueError("The baseline purchase month must precede the comparison month")
    return str(baseline), str(comparison)


def _minimum_count(value):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError("Minimum comparable orders must be a positive integer")
    try:
        count = index(value)
    except TypeError as error:
        raise ValueError("Minimum comparable orders must be a positive integer") from error
    if count <= 0:
        raise ValueError("Minimum comparable orders must be a positive integer")
    return count


def _percentage(numerator, denominator):
    return float(numerator / denominator * 100) if denominator else None


def _outcomes(frame, keys):
    summary = frame.groupby(keys, sort=True, observed=True).agg(
        delivered_orders=("order_id", "size"),
        punctuality_eligible_orders=("on_time_delivery", "count"),
        late_orders=("late", "sum"),
        usable_durations=("delivery_days", "count"),
        p90_delivery_days=("delivery_days", lambda values: values.quantile(0.90)),
        reviewed_orders=("average_review_score", "count"),
        paired_duration_review_orders=("paired", "sum"),
        mean_review_score=("average_review_score", "mean"),
    )
    denominator = summary["punctuality_eligible_orders"].where(summary["punctuality_eligible_orders"].gt(0))
    summary["late_rate_pct"] = summary["late_orders"].div(denominator).mul(100)
    return summary


def standardize_state_mix(state_monthly, baseline_month, comparison_month, min_comparisons=30):
    """Return state detail and descriptive mix-adjusted changes on common support.

    Include a known state only when both months meet the punctuality count
    threshold. Weight both months by the baseline distribution of supported
    orders. Return coverage relative to all punctuality-eligible orders in
    each month, including orders with unknown customer state.
    """
    baseline_month, comparison_month = _comparison_months(baseline_month, comparison_month)
    min_comparisons = _minimum_count(min_comparisons)
    count_columns = ["punctuality_eligible_orders", "late_orders"]
    keys = ["purchase_month", "customer_state"]
    relevant = state_monthly.loc[state_monthly["purchase_month"].isin([baseline_month, comparison_month]), keys + count_columns]
    if relevant[keys].isna().any().any() or relevant.duplicated(keys).any():
        raise ValueError("State-level results must have a unique, nonmissing purchase-month/state key")
    counts = relevant[count_columns].to_numpy(dtype=float, na_value=np.nan)
    if (not np.isfinite(counts).all() or (counts < 0).any() or (counts % 1 != 0).any()
            or (counts[:, 1] > counts[:, 0]).any()):
        raise ValueError("State-level counts must be nonnegative integers with late orders bounded by eligible orders")

    def for_month(month, prefix):
        rename = {"punctuality_eligible_orders": f"{prefix}_eligible", "late_orders": f"{prefix}_late"}
        return relevant.loc[relevant["purchase_month"].eq(month)].set_index("customer_state")[count_columns].rename(columns=rename)

    detail = for_month(baseline_month, "baseline").join(for_month(comparison_month, "comparison"), how="outer")
    detail = detail.fillna(0).astype("int64").sort_index()
    detail["supported"] = (
        (detail.index != UNKNOWN_STATE)
        & detail["baseline_eligible"].ge(min_comparisons)
        & detail["comparison_eligible"].ge(min_comparisons)
    )
    summary = {"min_comparisons": min_comparisons, "supported_states": int(detail["supported"].sum())}

    for prefix in ("baseline", "comparison"):
        eligible = detail[f"{prefix}_eligible"]
        late = detail[f"{prefix}_late"]
        supported = detail["supported"]
        total_eligible = int(eligible.sum())
        supported_eligible = int(eligible.loc[supported].sum())
        summary[f"{prefix}_eligible_orders"] = total_eligible
        summary[f"{prefix}_supported_eligible_orders"] = supported_eligible
        summary[f"{prefix}_coverage_pct"] = _percentage(supported_eligible, total_eligible)
        summary[f"{prefix}_observed_late_rate_pct"] = _percentage(int(late.sum()), total_eligible)
        summary[f"{prefix}_supported_late_rate_pct"] = _percentage(int(late.loc[supported].sum()), supported_eligible)
        detail[f"{prefix}_late_rate_pct"] = late.div(eligible.where(eligible.gt(0))).mul(100)
        detail[f"{prefix}_weight"] = eligible.where(supported).div(supported_eligible or np.nan)

    detail["within_state_contribution_pp"] = (
        detail["comparison_late_rate_pct"].sub(detail["baseline_late_rate_pct"]).mul(detail["baseline_weight"])
    )
    detail["mix_contribution_pp"] = (
        detail["comparison_weight"].sub(detail["baseline_weight"]).mul(detail["comparison_late_rate_pct"])
    )
    summary.update({
        "comparison_at_baseline_mix_pct": None,
        "within_state_change_pp": None,
        "mix_change_pp": None,
        "supported_observed_change_pp": None,
    })
    if summary["supported_states"]:
        adjusted = float(detail["baseline_weight"].mul(detail["comparison_late_rate_pct"]).sum())
        prior = summary["baseline_supported_late_rate_pct"]
        current = summary["comparison_supported_late_rate_pct"]
        within = float(detail["within_state_contribution_pp"].sum())
        mix = float(detail["mix_contribution_pp"].sum())
        if not (isclose(adjusted - prior, within, abs_tol=1e-10)
                and isclose(current - adjusted, mix, abs_tol=1e-10)):
            raise RuntimeError("State mix decomposition does not reconcile")
        summary.update({
            "comparison_at_baseline_mix_pct": adjusted,
            "within_state_change_pp": within,
            "mix_change_pp": mix,
            "supported_observed_change_pp": current - prior,
        })
    return detail.reset_index(), summary


def analyze_fulfillment(orders, baseline_month, comparison_month, min_comparisons=30):
    """Measure outcomes at order grain and compare state support at 10, 30, and 100 orders.

    The caller's minimum is included alongside the standard thresholds.
    Monthly summaries include every observed purchase month. State summaries
    preserve unknown state and count only delivered orders with known dates.
    """
    baseline_month, comparison_month = _comparison_months(baseline_month, comparison_month)
    min_comparisons = _minimum_count(min_comparisons)
    missing = DIMENSIONS.difference(orders.columns)
    if missing:
        raise ValueError(f"Fulfillment inputs are missing columns: {', '.join(sorted(missing))}")
    if orders["order_id"].isna().any() or not orders["order_id"].is_unique:
        raise ValueError("Fulfillment inputs require one row per nonmissing order ID")

    purchase_dates = pd.to_datetime(orders["purchase_timestamp"], errors="raise")
    if purchase_dates.dt.tz is not None:
        raise ValueError("Purchase timestamps must use the source calendar without timezone conversion")
    purchase_months = purchase_dates.dt.to_period("M").astype("string")
    month_index = pd.Index(purchase_months.dropna().unique()).sort_values().rename("purchase_month")
    mask = orders["order_status"].eq("delivered").fillna(False) & purchase_dates.notna()
    frame = orders.loc[mask, ["order_id", "on_time_delivery", "delivery_days", "average_review_score", "customer_state"]].copy()
    frame["purchase_month"] = purchase_months.loc[mask]

    states = frame["customer_state"].astype("string").str.strip().str.upper()
    frame["customer_state"] = states.mask(states.isin(["", UNKNOWN_STATE.upper()])).fillna(UNKNOWN_STATE)
    frame["on_time_delivery"] = frame["on_time_delivery"].astype("boolean")
    frame["late"] = frame["on_time_delivery"].eq(False).fillna(False)
    duration = pd.to_numeric(frame["delivery_days"], errors="raise")
    review = pd.to_numeric(frame["average_review_score"], errors="raise")
    frame["delivery_days"] = duration.where(np.isfinite(duration) & duration.ge(0))
    frame["average_review_score"] = review.where(review.between(1, 5))
    frame["paired"] = frame["delivery_days"].notna() & frame["average_review_score"].notna()

    monthly = _outcomes(frame, ["purchase_month"]).reindex(month_index)
    monthly[list(COUNT_FIELDS)] = monthly[list(COUNT_FIELDS)].fillna(0).astype("int64")
    state = _outcomes(frame, ["purchase_month", "customer_state"]).reset_index()
    state_totals = state.groupby("purchase_month", observed=True)[list(COUNT_FIELDS)].sum().reindex(month_index, fill_value=0)
    if not np.array_equal(state_totals.to_numpy(), monthly[list(COUNT_FIELDS)].to_numpy()):
        raise RuntimeError("Monthly state counts do not reconcile to delivered-order counts")

    sensitivity = []
    state_detail = None
    for threshold in sorted({10, 30, 100, min_comparisons}):
        detail, summary = standardize_state_mix(state, baseline_month, comparison_month, threshold)
        sensitivity.append(summary)
        if threshold == min_comparisons:
            state_detail = detail
    return {
        "monthly": monthly.reset_index(),
        "state_monthly": state,
        "state_mix": state_detail,
        "sensitivity": pd.DataFrame(sensitivity),
    }
