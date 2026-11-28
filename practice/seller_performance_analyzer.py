
"""Analyze Olist marketplace, seller, product, and order performance."""

import argparse

from math import ceil, isclose

import numpy as np
import pandas as pd

from pandas.api.types import (
    is_numeric_dtype,
    is_bool_dtype,
)

from data_quality_analyzer import (
    load_dataset,
    clean_order_items,
    reconcile_cleaning,
)


# ============================================================
# CONFIGURATION
# ============================================================

DATASET_FILENAME = "olist_order_items_dataset.csv"

KEY_COLUMNS = [
    "order_id",
    "order_item_id",
]

IDENTIFIER_COLUMNS = [
    "order_id",
    "seller_id",
    "product_id",
]

MONETARY_COLUMNS = [
    "price",
    "freight_value",
]

REQUIRED_COLUMNS = [
    "order_id",
    "order_item_id",
    "seller_id",
    "product_id",
    "price",
    "freight_value",
]

PRICE_BINS = [
    0,
    50,
    200,
    500,
    np.inf,
]

PRICE_LABELS = [
    "Budget",
    "Standard",
    "Mid-range",
    "Premium",
]

TOP_N = 10

MIN_ITEMS_FOR_FREIGHT_RANKING = 20

CONCENTRATION_THRESHOLD = 80.0

FINANCIAL_TOLERANCE = 0.01

PERCENTAGE_TOLERANCE = 1e-6


# ============================================================
# GENERAL UTILITIES
# ============================================================

def print_section(title: str) -> None:
    """Print a consistent report section heading."""

    print("\n" + "=" * 75)
    print(title)
    print("=" * 75)


def status(passed: bool) -> str:
    """Return a readable validation status."""

    return "PASS" if passed else "FAIL"


def format_currency(value) -> str:
    """Format a monetary value for reporting."""

    if pd.isna(value):
        return "N/A"

    return f"R${value:,.2f}"


def format_percentage(value) -> str:
    """Format a percentage for reporting."""

    if pd.isna(value):
        return "N/A"

    return f"{value:.2f}%"


def print_table(
    df: pd.DataFrame,
    *,
    include_index: bool = False,
) -> None:
    """Print a readable analytical table."""

    print(
        df.round(2).to_string(
            index=include_index
        )
    )


def safe_divide(
    numerator: float,
    denominator: float,
) -> float | None:
    """Calculate a scalar ratio with denominator protection."""

    if denominator <= 0:
        return None

    return numerator / denominator


def safe_percentage(
    numerator: float,
    denominator: float,
) -> float | None:
    """Calculate a scalar percentage."""

    ratio = safe_divide(
        numerator,
        denominator,
    )

    if ratio is None:
        return None

    return ratio * 100


def divide_series(
    numerator: pd.Series,
    denominator: pd.Series,
) -> pd.Series:
    """Calculate element-wise ratios with safe denominators."""

    return (
        numerator.astype("Float64")
        / denominator.where(denominator > 0)
    )


def contribution_percentage(
    values: pd.Series,
    total: float,
) -> pd.Series:
    """Calculate percentage contribution to a positive total."""

    if total <= 0:

        return pd.Series(
            pd.NA,
            index=values.index,
            dtype="Float64",
        )

    return (
        values.astype("Float64")
        / total
        * 100
    )


def financial_match(
    actual: float,
    expected: float,
) -> bool:
    """Compare monetary values using an absolute tolerance."""

    return isclose(
        float(actual),
        float(expected),
        rel_tol=0,
        abs_tol=FINANCIAL_TOLERANCE,
    )


# ============================================================
# TASK 1: ANALYTICAL INPUT VALIDATION
# ============================================================

def validate_analytical_input(
    df: pd.DataFrame,
) -> None:
    """Verify eligibility for commercial aggregation."""

    if not df.columns.is_unique:

        raise ValueError(
            "Duplicate DataFrame column labels detected."
        )

    missing_columns = (
        set(REQUIRED_COLUMNS)
        - set(df.columns)
    )

    if missing_columns:

        raise ValueError(
            f"Required columns are missing: "
            f"{sorted(missing_columns)}"
        )

    if df.empty:

        raise ValueError(
            "No eligible analytical records are available."
        )

    # Validate textual business identifiers.
    for column in IDENTIFIER_COLUMNS:

        values = df[column].astype("string")

        invalid_mask = (
            values.isna()
            | values.str.strip().eq("").fillna(False)
        )

        if invalid_mask.any():

            raise ValueError(
                f"Missing or blank identifiers in {column}."
            )

    # Validate item sequences.
    item_ids = df["order_item_id"]

    if (
        not is_numeric_dtype(item_ids)
        or is_bool_dtype(item_ids)
    ):

        raise TypeError(
            "order_item_id must contain numerical item sequences."
        )

    item_finite = (
        np.isfinite(item_ids)
        .fillna(False)
    )

    if not item_finite.all():

        raise ValueError(
            "Missing or nonfinite item sequences detected."
        )

    if (
        (item_ids <= 0).any()
        or (item_ids % 1 != 0).any()
    ):

        raise ValueError(
            "Item sequences must be positive whole numbers."
        )

    # Verify candidate-key uniqueness.
    if df.duplicated(
        subset=KEY_COLUMNS
    ).any():

        raise ValueError(
            "Duplicate order-item business keys detected."
        )

    # Verify monetary types and business constraints.
    for column in MONETARY_COLUMNS:

        values = df[column]

        if (
            not is_numeric_dtype(values)
            or is_bool_dtype(values)
        ):

            raise TypeError(
                f"{column} must have a numerical dtype."
            )

        finite_mask = (
            np.isfinite(values)
            .fillna(False)
        )

        if not finite_mask.all():

            raise ValueError(
                f"Missing or nonfinite values in {column}."
            )

        if (values < 0).any():

            raise ValueError(
                f"Negative monetary values in {column}."
            )

    # Source IDs are optional in isolated aggregation tests.
    # The Lesson 3.5 workflow supplies them for actual data.
    if "source_row_id" in df.columns:

        source_ids = df["source_row_id"]

        if (
            source_ids.isna().any()
            or not source_ids.is_unique
        ):

            raise ValueError(
                "Invalid source-row identifiers detected."
            )


def prepare_analytical_population() -> pd.DataFrame:
    """Load, clean, and reconcile the original order items."""

    raw_df = load_dataset(
        DATASET_FILENAME
    )

    clean_df, redundant_df, quarantined_df = (
        clean_order_items(raw_df)
    )

    source_reconciliation = reconcile_cleaning(
        raw_df,
        clean_df,
        redundant_df,
        quarantined_df,
    )

    if not source_reconciliation["all_passed"]:

        raise ValueError(
            "Lesson 3.5 source reconciliation failed."
        )

    validate_analytical_input(clean_df)

    print_section("1. ANALYTICAL POPULATION")

    print(f"Original records: {len(raw_df):,}")
    print(f"Clean records: {len(clean_df):,}")
    print(f"Redundant records: {len(redundant_df):,}")
    print(f"Quarantined records: {len(quarantined_df):,}")

    retention_rate = safe_percentage(
        len(clean_df),
        len(raw_df),
    )

    print(
        f"Record retention rate: "
        f"{format_percentage(retention_rate)}"
    )

    print("Source reconciliation: PASS")

    return clean_df


# ============================================================
# TASK 2: MARKETPLACE-LEVEL KPIs
# ============================================================

def calculate_marketplace_kpis(
    df: pd.DataFrame,
) -> dict:
    """Calculate commercial metrics for the eligible population."""

    item_count = len(df)

    distinct_orders = int(
        df["order_id"].nunique()
    )

    distinct_sellers = int(
        df["seller_id"].nunique()
    )

    distinct_products = int(
        df["product_id"].nunique()
    )

    merchandise_value = float(
        df["price"].sum()
    )

    freight_charges = float(
        df["freight_value"].sum()
    )

    combined_value = (
        merchandise_value
        + freight_charges
    )

    return {
        "item_count": item_count,
        "distinct_orders": distinct_orders,
        "distinct_sellers": distinct_sellers,
        "distinct_products": distinct_products,
        "merchandise_value": merchandise_value,
        "freight_charges": freight_charges,
        "combined_value": combined_value,

        "average_item_price": safe_divide(
            merchandise_value,
            item_count,
        ),

        "merchandise_per_order": safe_divide(
            merchandise_value,
            distinct_orders,
        ),

        "items_per_order": safe_divide(
            item_count,
            distinct_orders,
        ),

        "freight_to_price_pct": safe_percentage(
            freight_charges,
            merchandise_value,
        ),

        "freight_share_pct": safe_percentage(
            freight_charges,
            combined_value,
        ),
    }


def print_marketplace_kpis(
    metrics: dict,
) -> None:
    """Display marketplace-level commercial metrics."""

    print_section("2. MARKETPLACE KPIs")

    count_metrics = [
        "item_count",
        "distinct_orders",
        "distinct_sellers",
        "distinct_products",
    ]

    currency_metrics = [
        "merchandise_value",
        "freight_charges",
        "combined_value",
        "average_item_price",
        "merchandise_per_order",
    ]

    for name in count_metrics:

        label = name.replace("_", " ").capitalize()

        print(
            f"{label:<40}: "
            f"{metrics[name]:,}"
        )

    print()

    for name in currency_metrics:

        label = name.replace("_", " ").capitalize()

        print(
            f"{label:<40}: "
            f"{format_currency(metrics[name])}"
        )

    print(
        f"{'Items per represented order':<40}: "
        f"{metrics['items_per_order']:.4f}"
    )

    for name in [
        "freight_to_price_pct",
        "freight_share_pct",
    ]:

        label = name.replace("_", " ").capitalize()

        print(
            f"{label:<40}: "
            f"{format_percentage(metrics[name])}"
        )


# ============================================================
# TASK 3: SELLER PERFORMANCE
# ============================================================

def aggregate_seller_performance(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Produce one analytical record per observed seller."""

    summary = (
        df.groupby(
            "seller_id",
            as_index=False,
            sort=False,
            dropna=False,
            observed=True,
        )
        .agg(
            merchandise_value=("price", "sum"),
            freight_charges=("freight_value", "sum"),
            item_count=("order_id", "size"),
            distinct_orders=("order_id", "nunique"),
            distinct_products=("product_id", "nunique"),
            average_item_price=("price", "mean"),
            median_item_price=("price", "median"),
            minimum_item_price=("price", "min"),
            maximum_item_price=("price", "max"),
        )
    )

    summary["combined_value"] = (
        summary["merchandise_value"]
        + summary["freight_charges"]
    )

    summary["merchandise_per_order"] = divide_series(
        summary["merchandise_value"],
        summary["distinct_orders"],
    )

    summary["items_per_order"] = divide_series(
        summary["item_count"],
        summary["distinct_orders"],
    )

    summary["freight_to_price_pct"] = (
        divide_series(
            summary["freight_charges"],
            summary["merchandise_value"],
        )
        * 100
    )

    summary["freight_share_pct"] = (
        divide_series(
            summary["freight_charges"],
            summary["combined_value"],
        )
        * 100
    )

    marketplace_total = float(
        df["price"].sum()
    )

    summary["marketplace_share_pct"] = (
        contribution_percentage(
            summary["merchandise_value"],
            marketplace_total,
        )
    )

    summary["value_rank"] = (
        summary["merchandise_value"]
        .rank(
            method="dense",
            ascending=False,
        )
        .astype("Int64")
    )

    return (
        summary.sort_values(
            by=[
                "merchandise_value",
                "seller_id",
            ],
            ascending=[
                False,
                True,
            ],
        )
        .reset_index(drop=True)
    )


def rank_seller_freight_ratios(
    seller_summary: pd.DataFrame,
    min_items: int = MIN_ITEMS_FOR_FREIGHT_RANKING,
) -> pd.DataFrame:
    """Rank eligible sellers with defined freight ratios."""

    if min_items < 1:

        raise ValueError(
            "Minimum item threshold must be positive."
        )

    eligible_mask = (
        (seller_summary["item_count"] >= min_items)
        & seller_summary["freight_to_price_pct"].notna()
    )

    eligible = seller_summary.loc[
        eligible_mask
    ].copy()

    return (
        eligible.sort_values(
            by=[
                "freight_to_price_pct",
                "seller_id",
            ],
            ascending=[
                False,
                True,
            ],
        )
        .reset_index(drop=True)
    )


# ============================================================
# TASK 4: PRODUCT PERFORMANCE
# ============================================================

def aggregate_product_performance(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Produce one analytical record per observed product."""

    summary = (
        df.groupby(
            "product_id",
            as_index=False,
            sort=False,
            dropna=False,
            observed=True,
        )
        .agg(
            merchandise_value=("price", "sum"),
            freight_charges=("freight_value", "sum"),
            item_count=("order_id", "size"),
            distinct_orders=("order_id", "nunique"),
            distinct_sellers=("seller_id", "nunique"),
            average_item_price=("price", "mean"),
            average_freight=("freight_value", "mean"),
        )
    )

    summary["combined_value"] = (
        summary["merchandise_value"]
        + summary["freight_charges"]
    )

    summary["marketplace_share_pct"] = (
        contribution_percentage(
            summary["merchandise_value"],
            float(df["price"].sum()),
        )
    )

    summary["value_rank"] = (
        summary["merchandise_value"]
        .rank(
            method="dense",
            ascending=False,
        )
        .astype("Int64")
    )

    return (
        summary.sort_values(
            by=[
                "merchandise_value",
                "product_id",
            ],
            ascending=[
                False,
                True,
            ],
        )
        .reset_index(drop=True)
    )


def rank_products_by_volume(
    product_summary: pd.DataFrame,
) -> pd.DataFrame:
    """Rank products by item count."""

    return (
        product_summary.sort_values(
            by=[
                "item_count",
                "product_id",
            ],
            ascending=[
                False,
                True,
            ],
        )
        .reset_index(drop=True)
    )


# ============================================================
# TASK 5: ORDER-LEVEL ANALYSIS
# ============================================================

def aggregate_orders(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Produce one record per represented marketplace order."""

    summary = (
        df.groupby(
            "order_id",
            as_index=False,
            sort=False,
            dropna=False,
            observed=True,
        )
        .agg(
            merchandise_value=("price", "sum"),
            freight_charges=("freight_value", "sum"),
            item_count=("order_item_id", "size"),
            distinct_sellers=("seller_id", "nunique"),
        )
    )

    summary["combined_value"] = (
        summary["merchandise_value"]
        + summary["freight_charges"]
    )

    return summary


def aggregate_seller_orders(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Produce one record per seller-order relationship."""

    summary = (
        df.groupby(
            ["seller_id", "order_id"],
            as_index=False,
            sort=False,
            dropna=False,
            observed=True,
        )
        .agg(
            merchandise_value=("price", "sum"),
            freight_charges=("freight_value", "sum"),
            item_count=("order_item_id", "size"),
        )
    )

    summary["combined_value"] = (
        summary["merchandise_value"]
        + summary["freight_charges"]
    )

    return summary


def analyze_order_relationships(
    order_summary: pd.DataFrame,
    seller_order_summary: pd.DataFrame,
) -> dict:
    """Investigate multi-seller order participation."""

    order_count = len(order_summary)

    relationship_count = len(
        seller_order_summary
    )

    multi_seller_mask = (
        order_summary["distinct_sellers"] > 1
    )

    multi_seller_count = int(
        multi_seller_mask.sum()
    )

    additional_participations = (
        relationship_count - order_count
    )

    return {
        "marketplace_orders":
            order_count,

        "seller_order_relationships":
            relationship_count,

        "multi_seller_orders":
            multi_seller_count,

        "multi_seller_order_pct":
            safe_percentage(
                multi_seller_count,
                order_count,
            ),

        "additional_seller_participations":
            additional_participations,
    }


# ============================================================
# TASK 6: PRICE SEGMENT ANALYSIS
# ============================================================

def add_price_categories(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Assign mutually exclusive merchandise price categories."""

    result = df.copy()

    result["price_category"] = pd.cut(
        result["price"],
        bins=PRICE_BINS,
        labels=PRICE_LABELS,
        right=False,
        ordered=True,
    )

    if result["price_category"].isna().any():

        raise ValueError(
            "Unclassified item prices detected."
        )

    return result


def aggregate_price_segments(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Summarize every configured price segment."""

    summary = (
        df.groupby(
            "price_category",
            as_index=False,
            sort=True,
            dropna=False,
            observed=False,
        )
        .agg(
            merchandise_value=("price", "sum"),
            freight_charges=("freight_value", "sum"),
            item_count=("order_id", "size"),
            distinct_orders=("order_id", "nunique"),
            average_item_price=("price", "mean"),
        )
    )

    summary["combined_value"] = (
        summary["merchandise_value"]
        + summary["freight_charges"]
    )

    summary["item_share_pct"] = (
        contribution_percentage(
            summary["item_count"],
            len(df),
        )
    )

    summary["marketplace_share_pct"] = (
        contribution_percentage(
            summary["merchandise_value"],
            float(df["price"].sum()),
        )
    )

    return (
        summary.sort_values("price_category")
        .reset_index(drop=True)
    )


def build_price_pivot(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Build a seller-by-price-category merchandise matrix."""

    pivot = pd.pivot_table(
        df,
        index="seller_id",
        columns="price_category",
        values="price",
        aggfunc="sum",
        fill_value=0,
        observed=True,
    )

    # Ensure all configured categories appear as columns.
    # Avoid generating unnecessary categorical combinations.
    return pivot.reindex(
        columns=PRICE_LABELS,
        fill_value=0,
    )


def build_item_mix(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Build seller price-category percentages by item volume."""

    mix = pd.crosstab(
        df["seller_id"],
        df["price_category"],
        normalize="index",
    ) * 100

    return mix.reindex(
        columns=PRICE_LABELS,
        fill_value=0,
    )


# ============================================================
# TASK 7: SELLER CONCENTRATION
# ============================================================

def analyze_seller_concentration(
    seller_summary: pd.DataFrame,
) -> tuple[pd.DataFrame, dict]:
    """Calculate ranked and cumulative seller contributions."""

    ranked = (
        seller_summary.sort_values(
            by=[
                "merchandise_value",
                "seller_id",
            ],
            ascending=[
                False,
                True,
            ],
        )
        .reset_index(drop=True)
        .copy()
    )

    seller_count = len(ranked)

    total_value = float(
        ranked["merchandise_value"].sum()
    )

    ranked["cumulative_value"] = (
        ranked["merchandise_value"].cumsum()
    )

    ranked["marketplace_share_pct"] = (
        contribution_percentage(
            ranked["merchandise_value"],
            total_value,
        )
    )

    ranked["cumulative_share_pct"] = (
        contribution_percentage(
            ranked["cumulative_value"],
            total_value,
        )
    )

    metrics = {
        "seller_count": seller_count,
        "total_merchandise_value": total_value,
    }

    # Calculate fixed top-N concentration metrics.
    for n in [1, 10, 50, 100]:

        actual_count = min(
            n,
            seller_count,
        )

        top_value = float(
            ranked["merchandise_value"]
            .head(actual_count)
            .sum()
        )

        metrics[f"top_{n}_seller_count"] = (
            actual_count
        )

        metrics[f"top_{n}_share_pct"] = (
            safe_percentage(
                top_value,
                total_value,
            )
        )

    # Define the top fifth using upward integer rounding.
    top_20_count = ceil(
        seller_count * 0.20
    )

    top_20_value = float(
        ranked["merchandise_value"]
        .head(top_20_count)
        .sum()
    )

    metrics["top_20_pct_seller_count"] = (
        top_20_count
    )

    metrics["top_20_pct_share_pct"] = (
        safe_percentage(
            top_20_value,
            total_value,
        )
    )

    metrics["sellers_to_80_pct"] = None
    metrics["seller_pct_to_80_pct"] = None
    metrics["hhi"] = None

    if total_value > 0:

        reached_threshold = (
            ranked["cumulative_share_pct"]
            >= (
                CONCENTRATION_THRESHOLD
                - PERCENTAGE_TOLERANCE
            )
        )

        positions = np.flatnonzero(
            reached_threshold.to_numpy(
                dtype=bool,
                na_value=False,
            )
        )

        if len(positions) > 0:

            sellers_needed = int(
                positions[0]
            ) + 1

            metrics["sellers_to_80_pct"] = (
                sellers_needed
            )

            metrics["seller_pct_to_80_pct"] = (
                safe_percentage(
                    sellers_needed,
                    seller_count,
                )
            )

        # Internal seller contribution concentration index.
        metrics["hhi"] = float(
            ranked["marketplace_share_pct"]
            .pow(2)
            .sum()
        )

    return ranked, metrics


# ============================================================
# TASK 8: GROUP-LEVEL BENCHMARKS
# ============================================================

def add_seller_benchmarks(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Attach seller-level context to original order-item rows."""

    result = df.copy()

    grouped = result.groupby(
        "seller_id",
        sort=False,
        dropna=False,
        observed=True,
    )

    result["seller_total_merchandise"] = (
        grouped["price"]
        .transform("sum")
    )

    result["seller_average_item_price"] = (
        grouped["price"]
        .transform("mean")
    )

    result["seller_item_count"] = (
        grouped["order_id"]
        .transform("size")
    )

    result["seller_item_contribution_pct"] = (
        divide_series(
            result["price"],
            result["seller_total_merchandise"],
        )
        * 100
    )

    result["price_difference_from_seller_average"] = (
        result["price"]
        - result["seller_average_item_price"]
    )

    return result


# ============================================================
# TASK 9: AGGREGATION RECONCILIATION
# ============================================================

def reconcile_summary_groups(
    df: pd.DataFrame,
    summary: pd.DataFrame,
    group_columns: list[str],
    *,
    observed: bool = True,
) -> dict:
    """Reconcile the grain and additive metrics of one summary."""

    expected = df.groupby(
        group_columns,
        observed=observed,
        dropna=False,
        sort=True,
    )

    expected_money = expected[
        MONETARY_COLUMNS
    ].sum()

    expected_counts = expected.size()

    actual = summary.set_index(
        group_columns
    )

    key_complete = not bool(
        summary[group_columns]
        .isna()
        .any(axis=1)
        .any()
    )

    key_unique = actual.index.is_unique

    # Compare group identities, not just the number of groups.
    keys_match = (
        key_complete
        and key_unique
        and len(actual) == len(expected_counts)
        and set(actual.index.tolist())
        == set(expected_counts.index.tolist())
    )

    group_merchandise_match = False
    group_freight_match = False
    group_item_match = False

    if keys_match:

        aligned = actual.reindex(
            expected_counts.index
        )

        group_merchandise_match = bool(
            np.allclose(
                aligned["merchandise_value"].to_numpy(
                    dtype=float
                ),
                expected_money["price"].to_numpy(
                    dtype=float
                ),
                rtol=0,
                atol=FINANCIAL_TOLERANCE,
            )
        )

        group_freight_match = bool(
            np.allclose(
                aligned["freight_charges"].to_numpy(
                    dtype=float
                ),
                expected_money["freight_value"].to_numpy(
                    dtype=float
                ),
                rtol=0,
                atol=FINANCIAL_TOLERANCE,
            )
        )

        group_item_match = bool(
            np.array_equal(
                aligned["item_count"].to_numpy(),
                expected_counts.to_numpy(),
            )
        )

    combined_values_match = bool(
        np.allclose(
            summary["combined_value"].to_numpy(
                dtype=float
            ),
            (
                summary["merchandise_value"]
                + summary["freight_charges"]
            ).to_numpy(dtype=float),
            rtol=0,
            atol=FINANCIAL_TOLERANCE,
        )
    )

    return {
        "grain": bool(keys_match),

        "merchandise_total": financial_match(
            summary["merchandise_value"].sum(),
            df["price"].sum(),
        ),

        "freight_total": financial_match(
            summary["freight_charges"].sum(),
            df["freight_value"].sum(),
        ),

        "combined_total": financial_match(
            summary["combined_value"].sum(),
            df["price"].sum()
            + df["freight_value"].sum(),
        ),

        "combined_group_values":
            combined_values_match,

        "item_count":
            summary["item_count"].sum() == len(df),

        "group_merchandise":
            group_merchandise_match,

        "group_freight":
            group_freight_match,

        "group_item_counts":
            group_item_match,
    }


def reconcile_benchmarks(
    original_df: pd.DataFrame,
    benchmark_df: pd.DataFrame,
    seller_summary: pd.DataFrame,
) -> dict:
    """Verify transaction-level seller benchmarks."""

    same_records = original_df.equals(
        benchmark_df[original_df.columns]
    )

    key_unique = not bool(
        benchmark_df.duplicated(
            subset=KEY_COLUMNS
        ).any()
    )

    seller_lookup = seller_summary.set_index(
        "seller_id"
    )

    expected_totals = (
        benchmark_df["seller_id"]
        .map(seller_lookup["merchandise_value"])
    )

    expected_averages = (
        benchmark_df["seller_id"]
        .map(seller_lookup["average_item_price"])
    )

    expected_counts = (
        benchmark_df["seller_id"]
        .map(seller_lookup["item_count"])
    )

    total_match = bool(
        np.allclose(
            benchmark_df[
                "seller_total_merchandise"
            ].to_numpy(dtype=float),
            expected_totals.to_numpy(dtype=float),
            rtol=0,
            atol=FINANCIAL_TOLERANCE,
        )
    )

    average_match = bool(
        np.allclose(
            benchmark_df[
                "seller_average_item_price"
            ].to_numpy(dtype=float),
            expected_averages.to_numpy(dtype=float),
            rtol=0,
            atol=FINANCIAL_TOLERANCE,
        )
    )

    count_match = bool(
        np.array_equal(
            benchmark_df[
                "seller_item_count"
            ].to_numpy(),
            expected_counts.to_numpy(),
        )
    )

    positive_sellers = benchmark_df.loc[
        benchmark_df["seller_total_merchandise"] > 0
    ]

    contribution_totals = (
        positive_sellers.groupby(
            "seller_id",
            observed=True,
        )["seller_item_contribution_pct"]
        .sum(min_count=1)
    )

    positive_contributions_match = bool(
        np.allclose(
            contribution_totals.to_numpy(
                dtype=float,
                na_value=np.nan,
            ),
            100.0,
            rtol=0,
            atol=PERCENTAGE_TOLERANCE,
        )
    )

    zero_value_sellers = benchmark_df.loc[
        benchmark_df["seller_total_merchandise"] == 0
    ]

    zero_contributions_undefined = bool(
        zero_value_sellers[
            "seller_item_contribution_pct"
        ].isna().all()
    )

    return {
        "original_records_preserved":
            same_records,

        "order_item_keys_unique":
            key_unique,

        "seller_totals_match":
            total_match,

        "seller_averages_match":
            average_match,

        "seller_counts_match":
            count_match,

        "positive_seller_contributions":
            positive_contributions_match,

        "zero_seller_contributions_undefined":
            zero_contributions_undefined,
    }


def reconcile_aggregations(
    df: pd.DataFrame,
    seller_summary: pd.DataFrame,
    product_summary: pd.DataFrame,
    order_summary: pd.DataFrame,
    seller_order_summary: pd.DataFrame,
    price_segment_summary: pd.DataFrame,
    price_pivot: pd.DataFrame,
    *,
    benchmark_df: pd.DataFrame | None = None,
    item_mix: pd.DataFrame | None = None,
) -> dict:
    """Reconcile all commercial aggregation outputs."""

    configurations = [
        (
            "seller",
            seller_summary,
            ["seller_id"],
            True,
        ),
        (
            "product",
            product_summary,
            ["product_id"],
            True,
        ),
        (
            "order",
            order_summary,
            ["order_id"],
            True,
        ),
        (
            "seller_order",
            seller_order_summary,
            ["seller_id", "order_id"],
            True,
        ),
        (
            "price_segment",
            price_segment_summary,
            ["price_category"],
            False,
        ),
    ]

    checks = {}

    for name, summary, keys, observed in configurations:

        group_checks = reconcile_summary_groups(
            df,
            summary,
            keys,
            observed=observed,
        )

        for check_name, passed in group_checks.items():

            checks[
                f"{name}_{check_name}"
            ] = bool(passed)

    # Distinct entity and relationship counts.
    checks["seller_count"] = (
        len(seller_summary)
        == df["seller_id"].nunique()
    )

    checks["product_count"] = (
        len(product_summary)
        == df["product_id"].nunique()
    )

    checks["order_count"] = (
        len(order_summary)
        == df["order_id"].nunique()
    )

    distinct_pairs = len(
        df[["seller_id", "order_id"]]
        .drop_duplicates()
    )

    checks["seller_order_count"] = (
        len(seller_order_summary)
        == distinct_pairs
    )

    checks["seller_distinct_order_relationships"] = (
        seller_summary["distinct_orders"].sum()
        == len(seller_order_summary)
    )

    checks["order_distinct_seller_relationships"] = (
        order_summary["distinct_sellers"].sum()
        == len(seller_order_summary)
    )

    # Verify all records have a valid price classification.
    checks["price_classification_complete"] = bool(
        df["price_category"].notna().all()
    )

    checks["all_price_categories_present"] = (
        set(
            price_segment_summary[
                "price_category"
            ].tolist()
        )
        == set(PRICE_LABELS)
    )

    # Contribution percentages.
    total_value = float(
        df["price"].sum()
    )

    contribution_tables = {
        "seller": seller_summary,
        "product": product_summary,
        "price_segment": price_segment_summary,
    }

    for name, summary in contribution_tables.items():

        shares = summary["marketplace_share_pct"]

        if total_value > 0:

            expected_shares = (
                summary["merchandise_value"]
                / total_value
                * 100
            )

            checks[f"{name}_contributions"] = bool(
                np.allclose(
                    shares.to_numpy(
                        dtype=float,
                        na_value=np.nan,
                    ),
                    expected_shares.to_numpy(
                        dtype=float
                    ),
                    rtol=0,
                    atol=PERCENTAGE_TOLERANCE,
                )
                and isclose(
                    float(shares.sum()),
                    100.0,
                    rel_tol=0,
                    abs_tol=PERCENTAGE_TOLERANCE,
                )
            )

        else:

            checks[f"{name}_contributions"] = bool(
                shares.isna().all()
            )

    checks["price_segment_item_shares"] = isclose(
        float(
            price_segment_summary[
                "item_share_pct"
            ].sum()
        ),
        100.0,
        rel_tol=0,
        abs_tol=PERCENTAGE_TOLERANCE,
    )

    # Reconstruct the overall item average.
    weighted_average = np.average(
        seller_summary[
            "average_item_price"
        ].to_numpy(dtype=float),

        weights=seller_summary[
            "item_count"
        ].to_numpy(dtype=float),
    )

    checks["weighted_average"] = financial_match(
        weighted_average,
        df["price"].mean(),
    )

    # Reconcile the full pivot, not a displayed top-N subset.
    expected_pivot = (
        df.groupby(
            ["seller_id", "price_category"],
            observed=True,
            dropna=False,
        )["price"]
        .sum()
        .unstack(fill_value=0)
        .reindex(
            columns=PRICE_LABELS,
            fill_value=0,
        )
    )

    pivot_keys_match = (
        price_pivot.index.is_unique
        and price_pivot.columns.is_unique
        and set(price_pivot.index.tolist())
        == set(expected_pivot.index.tolist())
        and set(price_pivot.columns)
        == set(PRICE_LABELS)
    )

    checks["pivot_grain"] = pivot_keys_match

    checks["pivot_total"] = financial_match(
        price_pivot.to_numpy(dtype=float).sum(),
        total_value,
    )

    checks["pivot_group_values"] = False

    if pivot_keys_match:

        aligned_pivot = price_pivot.reindex(
            index=expected_pivot.index,
            columns=PRICE_LABELS,
        )

        checks["pivot_group_values"] = bool(
            np.allclose(
                aligned_pivot.to_numpy(dtype=float),
                expected_pivot.to_numpy(dtype=float),
                rtol=0,
                atol=FINANCIAL_TOLERANCE,
            )
        )

    if item_mix is not None:

        expected_mix = (
            df.groupby(
                ["seller_id", "price_category"],
                observed=True,
                dropna=False,
            )
            .size()
            .unstack(fill_value=0)
            .reindex(
                columns=PRICE_LABELS,
                fill_value=0,
            )
        )

        expected_mix = (
            expected_mix.div(
                expected_mix.sum(axis=1),
                axis=0,
            )
            * 100
        )

        mix_keys_match = (
            item_mix.index.is_unique
            and item_mix.columns.is_unique
            and set(item_mix.index.tolist())
            == set(expected_mix.index.tolist())
            and set(item_mix.columns)
            == set(PRICE_LABELS)
        )

        checks["item_mix_grain"] = mix_keys_match
        checks["item_mix_values"] = False

        if mix_keys_match:

            aligned_mix = item_mix.reindex(
                index=expected_mix.index,
                columns=PRICE_LABELS,
            )

            checks["item_mix_values"] = bool(
                np.allclose(
                    aligned_mix.to_numpy(dtype=float),
                    expected_mix.to_numpy(dtype=float),
                    rtol=0,
                    atol=PERCENTAGE_TOLERANCE,
                )
            )

        checks["item_mix_row_percentages"] = bool(
            np.allclose(
                item_mix.sum(axis=1).to_numpy(
                    dtype=float
                ),
                100.0,
                rtol=0,
                atol=PERCENTAGE_TOLERANCE,
            )
        )

    if benchmark_df is not None:

        benchmark_checks = reconcile_benchmarks(
            df,
            benchmark_df,
            seller_summary,
        )

        for name, passed in benchmark_checks.items():

            checks[
                f"benchmark_{name}"
            ] = bool(passed)

    checks = {
        name: bool(passed)
        for name, passed in checks.items()
    }

    return {
        "checks": checks,
        "all_passed": all(checks.values()),
    }


def print_reconciliation(
    reconciliation: dict,
) -> None:
    """Display validation results."""

    print_section("9. AGGREGATION RECONCILIATION")

    for name, passed in reconciliation["checks"].items():

        label = (
            name.replace("_", " ")
            .capitalize()
        )

        print(
            f"{label:<58}: "
            f"{status(passed)}"
        )

    print(
        f"\nOverall reconciliation: "
        f"{status(reconciliation['all_passed'])}"
    )


# ============================================================
# TASK 10A: BUSINESS REPORTING
# ============================================================

def print_seller_report(
    seller_summary: pd.DataFrame,
) -> None:
    """Display the leading sellers by recorded value."""

    print_section(
        f"3. TOP {TOP_N} SELLERS BY MERCHANDISE VALUE"
    )

    columns = [
        "seller_id",
        "merchandise_value",
        "item_count",
        "distinct_orders",
        "average_item_price",
        "freight_to_price_pct",
        "marketplace_share_pct",
        "value_rank",
    ]

    print_table(
        seller_summary[columns].head(TOP_N)
    )


def print_product_report(
    product_summary: pd.DataFrame,
) -> None:
    """Display product rankings by value and item volume."""

    print_section("4. PRODUCT PERFORMANCE")

    columns = [
        "product_id",
        "merchandise_value",
        "item_count",
        "distinct_orders",
        "distinct_sellers",
        "average_item_price",
    ]

    print(f"\nTop {TOP_N} products by merchandise value:")

    print_table(
        product_summary[columns].head(TOP_N)
    )

    print(f"\nTop {TOP_N} products by item volume:")

    volume_ranked = rank_products_by_volume(
        product_summary
    )

    print_table(
        volume_ranked[columns].head(TOP_N)
    )


def print_order_report(
    order_metrics: dict,
) -> None:
    """Display order participation metrics."""

    print_section("5. ORDER AND SELLER-ORDER ANALYSIS")

    for name, value in order_metrics.items():

        label = name.replace("_", " ").capitalize()

        if name.endswith("_pct"):

            formatted = format_percentage(value)

        else:

            formatted = f"{value:,}"

        print(f"{label:<45}: {formatted}")

    print(
        "\nSeller-order relationships are not necessarily "
        "distinct marketplace orders."
    )


def print_price_report(
    segment_summary: pd.DataFrame,
    price_pivot: pd.DataFrame,
    item_mix: pd.DataFrame,
    seller_summary: pd.DataFrame,
) -> None:
    """Display price segments and leading-seller matrices."""

    print_section("6. PRICE SEGMENT PERFORMANCE")

    print_table(segment_summary)

    top_seller_ids = (
        seller_summary["seller_id"]
        .head(TOP_N)
        .tolist()
    )

    print("\nMerchandise value by seller and price category:")

    print_table(
        price_pivot.reindex(top_seller_ids),
        include_index=True,
    )

    print("\nSeller item-volume mix by price category (%):")

    print_table(
        item_mix.reindex(top_seller_ids),
        include_index=True,
    )


def print_concentration_report(
    metrics: dict,
) -> None:
    """Display seller concentration metrics."""

    print_section("7. SELLER CONCENTRATION")

    print(
        f"Observed sellers: "
        f"{metrics['seller_count']:,}"
    )

    for n in [1, 10, 50, 100]:

        actual_count = metrics[
            f"top_{n}_seller_count"
        ]

        share = metrics[
            f"top_{n}_share_pct"
        ]

        print(
            f"Top {n:>3} seller contribution "
            f"({actual_count} included): "
            f"{format_percentage(share)}"
        )

    print(
        f"\nTop 20% seller count: "
        f"{metrics['top_20_pct_seller_count']:,}"
    )

    print(
        f"Top 20% seller contribution: "
        f"{format_percentage(metrics['top_20_pct_share_pct'])}"
    )

    sellers_needed = metrics["sellers_to_80_pct"]

    if sellers_needed is None:

        print("Sellers needed to reach 80%: N/A")

    else:

        print(
            f"Sellers needed to reach 80%: "
            f"{sellers_needed:,}"
        )

    print(
        f"Percentage of sellers needed to reach 80%: "
        f"{format_percentage(metrics['seller_pct_to_80_pct'])}"
    )

    if metrics["hhi"] is None:

        print("Internal seller concentration HHI: N/A")

    else:

        print(
            f"Internal seller concentration HHI: "
            f"{metrics['hhi']:,.2f}"
        )


def print_freight_report(
    freight_ranking: pd.DataFrame,
    marketplace_kpis: dict,
) -> None:
    """Report relative freight charges for eligible sellers."""

    print_section("8. SELLER FREIGHT RATIO ANALYSIS")

    print(
        f"Minimum item threshold: "
        f"{MIN_ITEMS_FOR_FREIGHT_RANKING}"
    )

    print(
        f"Sellers qualifying for comparison: "
        f"{len(freight_ranking):,}"
    )

    print(
        f"Marketplace freight-to-price ratio: "
        f"{format_percentage(marketplace_kpis['freight_to_price_pct'])}"
    )

    if freight_ranking.empty:

        print("\nNo sellers qualify for the ranking.")

        return

    columns = [
        "seller_id",
        "item_count",
        "merchandise_value",
        "freight_charges",
        "freight_to_price_pct",
    ]

    print_table(
        freight_ranking[columns].head(TOP_N)
    )

    print(
        "\nHigh freight-to-price ratios are screening "
        "indicators, not proof of logistics inefficiency."
    )


def print_business_findings(
    marketplace_kpis: dict,
    seller_summary: pd.DataFrame,
    product_summary: pd.DataFrame,
    concentration_metrics: dict,
    freight_ranking: pd.DataFrame,
) -> None:
    """Communicate descriptive commercial findings."""

    print_section("10. BUSINESS FINDINGS AND LIMITATIONS")

    top_seller = seller_summary.iloc[0]

    top_product = product_summary.iloc[0]

    top_volume_product = (
        rank_products_by_volume(product_summary)
        .iloc[0]
    )

    print("\nA. LEADING SELLER")

    print(f"Seller: {top_seller['seller_id']}")

    print(
        f"Recorded merchandise value: "
        f"{format_currency(top_seller['merchandise_value'])}"
    )

    print(
        f"Share of eligible marketplace value: "
        f"{format_percentage(top_seller['marketplace_share_pct'])}"
    )

    print(
        "\nManagement implication: investigate key-seller "
        "dependency, retention, and long-term performance."
    )

    print("\nB. LEADING PRODUCTS")

    print(
        f"Highest-value product: "
        f"{top_product['product_id']}"
    )

    print(
        f"Recorded merchandise value: "
        f"{format_currency(top_product['merchandise_value'])}"
    )

    print(
        f"Highest-volume product: "
        f"{top_volume_product['product_id']}"
    )

    print(
        f"Eligible item records: "
        f"{top_volume_product['item_count']:,}"
    )

    print(
        "\nManagement implication: evaluate product value "
        "and item volume as distinct commercial indicators."
    )

    print("\nC. SELLER CONCENTRATION")

    top_20_share = concentration_metrics[
        "top_20_pct_share_pct"
    ]

    sellers_needed = concentration_metrics[
        "sellers_to_80_pct"
    ]

    print(
        f"Top 20% of sellers contribute: "
        f"{format_percentage(top_20_share)}"
    )

    if sellers_needed is not None:

        print(
            f"Sellers required to reach 80% of value: "
            f"{sellers_needed:,}"
        )

    else:

        print(
            "The concentration threshold is unavailable "
            "because total merchandise value is zero."
        )

    print("\nD. RELATIVE FREIGHT CHARGES")

    if not freight_ranking.empty:

        highest_freight_seller = (
            freight_ranking.iloc[0]
        )

        ratio = float(
            highest_freight_seller[
                "freight_to_price_pct"
            ]
        )

        marketplace_ratio = marketplace_kpis[
            "freight_to_price_pct"
        ]

        print(
            f"Highest-ratio eligible seller: "
            f"{highest_freight_seller['seller_id']}"
        )

        print(
            f"Seller freight-to-price ratio: "
            f"{format_percentage(ratio)}"
        )

        if marketplace_ratio is not None:

            difference = ratio - marketplace_ratio

            print(
                f"Difference from marketplace aggregate: "
                f"{difference:+.2f} percentage points"
            )

        print(
            "Investigate product mix, package dimensions, "
            "shipping destinations, and freight pricing."
        )

    else:

        print(
            "No sellers qualify for relative freight comparison."
        )

    print("\nE. ANALYTICAL LIMITATIONS")

    limitations = [
        (
            "Recorded merchandise value is not "
            "Olist's recognized corporate revenue."
        ),
        (
            "Order statuses have not yet been joined "
            "to the order-item dataset."
        ),
        (
            "Freight charges are not necessarily "
            "actual logistics costs."
        ),
        (
            "Profitability cannot be established "
            "without sufficient cost information."
        ),
        (
            "Contribution percentages refer only "
            "to the eligible analytical population."
        ),
        (
            "Seller and product distinct order counts "
            "are not generally additive."
        ),
        (
            "The freight-ranking eligibility threshold "
            "is an educational screening policy."
        ),
        (
            "Descriptive rankings do not establish "
            "causal explanations or future performance."
        ),
    ]

    for limitation in limitations:

        print(f"- {limitation}")


# ============================================================
# REUSABLE ANALYTICAL WORKFLOW
# ============================================================

def build_analysis(
    df: pd.DataFrame,
) -> dict:
    """Construct and validate all analytical outputs."""

    validate_analytical_input(df)

    segmented_df = add_price_categories(df)

    marketplace_kpis = calculate_marketplace_kpis(
        segmented_df
    )

    seller_summary = aggregate_seller_performance(
        segmented_df
    )

    product_summary = aggregate_product_performance(
        segmented_df
    )

    order_summary = aggregate_orders(
        segmented_df
    )

    seller_order_summary = aggregate_seller_orders(
        segmented_df
    )

    price_segment_summary = aggregate_price_segments(
        segmented_df
    )

    price_pivot = build_price_pivot(
        segmented_df
    )

    item_mix = build_item_mix(
        segmented_df
    )

    ranked_sellers, concentration_metrics = (
        analyze_seller_concentration(
            seller_summary
        )
    )

    benchmark_df = add_seller_benchmarks(
        segmented_df
    )

    freight_ranking = rank_seller_freight_ratios(
        seller_summary
    )

    order_metrics = analyze_order_relationships(
        order_summary,
        seller_order_summary,
    )

    reconciliation = reconcile_aggregations(
        segmented_df,
        seller_summary,
        product_summary,
        order_summary,
        seller_order_summary,
        price_segment_summary,
        price_pivot,
        benchmark_df=benchmark_df,
        item_mix=item_mix,
    )

    return {
        "marketplace_kpis": marketplace_kpis,
        "seller_summary": seller_summary,
        "product_summary": product_summary,
        "order_summary": order_summary,
        "seller_order_summary": seller_order_summary,
        "order_metrics": order_metrics,
        "price_segment_summary": price_segment_summary,
        "price_pivot": price_pivot,
        "item_mix": item_mix,
        "ranked_sellers": ranked_sellers,
        "concentration_metrics": concentration_metrics,
        "benchmark_df": benchmark_df,
        "freight_ranking": freight_ranking,
        "reconciliation": reconciliation,
    }


# ============================================================
# TASK 10B: AUTOMATED TESTING
# ============================================================

def build_test_dataset() -> pd.DataFrame:
    """Create a controlled, eligible order-item population."""

    return pd.DataFrame({
        "order_id": [
            "A001", "A001", "A002", "A003",
            "A004", "A005", "A006", "A007",
        ],
        "order_item_id": [
            1, 2, 1, 1, 1, 1, 1, 1,
        ],
        "seller_id": [
            "S001", "S002", "S001", "S003",
            "S002", "S001", "S003", "S002",
        ],
        "product_id": [
            "P001", "P003", "P002", "P005",
            "P004", "P003", "P005", "P003",
        ],
        "price": [
            1000, 50, 500, 300,
            700, 100, 400, 150,
        ],
        "freight_value": [
            100, 10, 50, 60,
            70, 15, 80, 25,
        ],
    })


def expect_invalid_input(
    df: pd.DataFrame,
) -> None:
    """Verify that invalid analytical input is rejected."""

    try:

        validate_analytical_input(df)

    except (ValueError, TypeError):

        return

    raise AssertionError(
        "Invalid analytical input was unexpectedly accepted."
    )


def run_aggregation_tests() -> None:
    """Test aggregation functions and important edge cases."""

    print_section("AUTOMATED AGGREGATION TESTS")

    test_df = build_test_dataset()

    original_snapshot = test_df.copy(deep=True)

    results = build_analysis(test_df)

    kpis = results["marketplace_kpis"]
    sellers = results["seller_summary"]
    products = results["product_summary"]
    orders = results["order_summary"]
    seller_orders = results["seller_order_summary"]
    segments = results["price_segment_summary"]
    concentration = results["concentration_metrics"]

    # --------------------------------------------------------
    # TEST 1: Marketplace counts
    # --------------------------------------------------------

    assert kpis["item_count"] == 8
    assert kpis["distinct_orders"] == 7
    assert kpis["distinct_sellers"] == 3
    assert kpis["distinct_products"] == 5

    # --------------------------------------------------------
    # TEST 2: Marketplace financial metrics
    # --------------------------------------------------------

    assert financial_match(
        kpis["merchandise_value"],
        3200.0,
    )

    assert financial_match(
        kpis["freight_charges"],
        410.0,
    )

    assert financial_match(
        kpis["combined_value"],
        3610.0,
    )

    assert financial_match(
        kpis["average_item_price"],
        400.0,
    )

    assert financial_match(
        kpis["merchandise_per_order"],
        3200 / 7,
    )

    assert isclose(
        kpis["freight_to_price_pct"],
        12.8125,
        rel_tol=0,
        abs_tol=PERCENTAGE_TOLERANCE,
    )

    # --------------------------------------------------------
    # TEST 3: Seller-level aggregation
    # --------------------------------------------------------

    assert len(sellers) == 3

    seller_lookup = sellers.set_index(
        "seller_id"
    )

    assert seller_lookup.loc[
        "S001", "merchandise_value"
    ] == 1600

    assert seller_lookup.loc[
        "S002", "merchandise_value"
    ] == 900

    assert seller_lookup.loc[
        "S003", "merchandise_value"
    ] == 700

    assert sellers.iloc[0]["seller_id"] == "S001"

    # --------------------------------------------------------
    # TEST 4: Product rankings
    # --------------------------------------------------------

    assert len(products) == 5

    assert products.iloc[0]["product_id"] == "P001"

    product_volume_ranking = (
        rank_products_by_volume(products)
    )

    assert product_volume_ranking.iloc[0][
        "product_id"
    ] == "P003"

    # --------------------------------------------------------
    # TEST 5: Order and seller-order granularity
    # --------------------------------------------------------

    assert len(orders) == 7

    assert len(seller_orders) == 8

    assert results["order_metrics"][
        "multi_seller_orders"
    ] == 1

    assert sellers["distinct_orders"].sum() == 8

    # --------------------------------------------------------
    # TEST 6: Price-segment aggregation
    # --------------------------------------------------------

    segment_lookup = segments.set_index(
        "price_category"
    )

    expected_segment_values = {
        "Budget": (0, 0),
        "Standard": (3, 300),
        "Mid-range": (2, 700),
        "Premium": (3, 2200),
    }

    for category, expected in expected_segment_values.items():

        expected_count, expected_value = expected

        assert segment_lookup.loc[
            category, "item_count"
        ] == expected_count

        assert financial_match(
            segment_lookup.loc[
                category, "merchandise_value"
            ],
            expected_value,
        )

    assert pd.isna(
        segment_lookup.loc[
            "Budget", "average_item_price"
        ]
    )

    # --------------------------------------------------------
    # TEST 7: Seller concentration
    # --------------------------------------------------------

    assert isclose(
        concentration["top_1_share_pct"],
        50.0,
    )

    assert concentration["sellers_to_80_pct"] == 3

    assert concentration["top_20_pct_seller_count"] == 1

    assert concentration["top_10_seller_count"] == 3

    assert isclose(
        concentration["top_10_share_pct"],
        100.0,
    )

    # --------------------------------------------------------
    # TEST 8: Freight-ranking eligibility
    # --------------------------------------------------------

    assert results["freight_ranking"].empty

    small_sample_ranking = rank_seller_freight_ratios(
        sellers,
        min_items=2,
    )

    assert len(small_sample_ranking) == 3

    assert small_sample_ranking.iloc[0][
        "seller_id"
    ] == "S003"

    # --------------------------------------------------------
    # TEST 9: Benchmark transformation
    # --------------------------------------------------------

    benchmark_df = results["benchmark_df"]

    assert len(benchmark_df) == 8

    assert benchmark_df.iloc[0][
        "seller_total_merchandise"
    ] == 1600

    assert isclose(
        benchmark_df.iloc[0][
            "seller_item_contribution_pct"
        ],
        62.5,
    )

    # --------------------------------------------------------
    # TEST 10: Complete analytical reconciliation
    # --------------------------------------------------------

    assert results["reconciliation"]["all_passed"]

    # --------------------------------------------------------
    # TEST 11: Original DataFrame remains unchanged
    # --------------------------------------------------------

    pd.testing.assert_frame_equal(
        test_df,
        original_snapshot,
    )

    # --------------------------------------------------------
    # TEST 12: Zero-merchandise-value population
    # --------------------------------------------------------

    zero_df = test_df.copy()

    zero_df["price"] = 0

    zero_results = build_analysis(
        zero_df
    )

    zero_kpis = zero_results[
        "marketplace_kpis"
    ]

    assert zero_kpis["merchandise_value"] == 0

    assert zero_kpis["freight_to_price_pct"] is None

    assert isclose(
        zero_kpis["freight_share_pct"],
        100.0,
    )

    assert zero_results[
        "seller_summary"
    ]["marketplace_share_pct"].isna().all()

    assert zero_results[
        "concentration_metrics"
    ]["sellers_to_80_pct"] is None

    assert zero_results[
        "concentration_metrics"
    ]["hhi"] is None

    assert zero_results[
        "reconciliation"
    ]["all_passed"]

    # --------------------------------------------------------
    # TEST 13: Tied seller rankings
    # --------------------------------------------------------

    tie_df = test_df.copy()

    tie_df["price"] = (
        tie_df["seller_id"]
        .map({
            "S001": 100,
            "S002": 100,
            "S003": 100,
        })
    )

    tied_sellers = aggregate_seller_performance(
        tie_df
    )

    assert tied_sellers[
        "seller_id"
    ].tolist() == [
        "S001",
        "S002",
        "S003",
    ]

    assert tied_sellers[
        "value_rank"
    ].tolist() == [
        1,
        1,
        2,
    ]

    # --------------------------------------------------------
    # TEST 14: Price category boundaries
    # --------------------------------------------------------

    boundaries = pd.DataFrame({
        "price": [
            0,
            49.99,
            50,
            199.99,
            200,
            499.99,
            500,
        ],
    })

    categorized = add_price_categories(
        boundaries
    )

    assert categorized[
        "price_category"
    ].astype("string").tolist() == [
        "Budget",
        "Budget",
        "Standard",
        "Standard",
        "Mid-range",
        "Mid-range",
        "Premium",
    ]

    # --------------------------------------------------------
    # TEST 15: Invalid input rejection
    # --------------------------------------------------------

    expect_invalid_input(
        test_df.iloc[0:0].copy()
    )

    missing_seller = test_df.copy()

    missing_seller.loc[
        0, "seller_id"
    ] = None

    expect_invalid_input(missing_seller)

    blank_product = test_df.copy()

    blank_product.loc[
        0, "product_id"
    ] = "   "

    expect_invalid_input(blank_product)

    negative_price = test_df.copy()

    negative_price.loc[
        0, "price"
    ] = -100

    expect_invalid_input(negative_price)

    duplicate_key = pd.concat(
        [test_df, test_df.iloc[[0]]],
        ignore_index=True,
    )

    expect_invalid_input(duplicate_key)

    fractional_item = test_df.astype({
        "order_item_id": "float64"
    })

    fractional_item.loc[
        0, "order_item_id"
    ] = 1.5

    expect_invalid_input(fractional_item)

    infinite_freight = test_df.astype({
        "freight_value": "float64"
    })

    infinite_freight.loc[
        0, "freight_value"
    ] = np.inf

    expect_invalid_input(infinite_freight)

    # --------------------------------------------------------
    # TEST 16: Detect offsetting group-level errors
    # --------------------------------------------------------

    incorrect_sellers = sellers.copy()

    incorrect_sellers.loc[
        0, "merchandise_value"
    ] += 50

    incorrect_sellers.loc[
        1, "merchandise_value"
    ] -= 50

    group_checks = reconcile_summary_groups(
        test_df,
        incorrect_sellers,
        ["seller_id"],
    )

    # Overall total still matches.
    assert group_checks["merchandise_total"]

    # Individual seller amounts do not match.
    assert not group_checks["group_merchandise"]

    # --------------------------------------------------------
    # TEST 17: Exact 80% concentration boundary
    # --------------------------------------------------------

    threshold_example = pd.DataFrame({
        "seller_id": ["A", "B", "C"],
        "merchandise_value": [50, 30, 20],
    })

    _, threshold_metrics = (
        analyze_seller_concentration(
            threshold_example
        )
    )

    assert threshold_metrics[
        "sellers_to_80_pct"
    ] == 2

    print_section("AUTOMATED TEST RESULTS")

    print("All 17 test groups passed successfully.")


# ============================================================
# MAIN WORKFLOW
# ============================================================

def main() -> None:
    """Execute the complete Olist commercial analysis."""

    print_section(
        "OLIST COMMERCIAL PERFORMANCE ANALYSIS"
    )

    clean_df = prepare_analytical_population()

    results = build_analysis(
        clean_df
    )

    # Do not publish business findings when validation fails.
    if not results["reconciliation"]["all_passed"]:

        print_reconciliation(
            results["reconciliation"]
        )

        raise ValueError(
            "Aggregation reconciliation failed."
        )

    print_marketplace_kpis(
        results["marketplace_kpis"]
    )

    print_seller_report(
        results["seller_summary"]
    )

    print_product_report(
        results["product_summary"]
    )

    print_order_report(
        results["order_metrics"]
    )

    print_price_report(
        results["price_segment_summary"],
        results["price_pivot"],
        results["item_mix"],
        results["seller_summary"],
    )

    print_concentration_report(
        results["concentration_metrics"]
    )

    print_freight_report(
        results["freight_ranking"],
        results["marketplace_kpis"],
    )

    print_reconciliation(
        results["reconciliation"]
    )

    print_business_findings(
        results["marketplace_kpis"],
        results["seller_summary"],
        results["product_summary"],
        results["concentration_metrics"],
        results["freight_ranking"],
    )

    print_section("ANALYSIS COMPLETE")

    print(
        "All required aggregation reconciliation "
        "checks passed."
    )

    print(
        "Original source files remain unchanged."
    )


# ============================================================
# PROGRAM ENTRY POINT
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Olist commercial performance analyzer."
    )

    parser.add_argument(
        "--test",
        action="store_true",
        help="Run controlled aggregation tests.",
    )

    args = parser.parse_args()

    if args.test:

        run_aggregation_tests()

    else:

        main()
