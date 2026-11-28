
"""Analyze missing values, duplicates, and data quality in Olist datasets."""

import argparse
from decimal import Decimal, InvalidOperation
from math import fsum, isclose
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

DATASET_FILES = {
    "order_items": "olist_order_items_dataset.csv",
    "orders": "olist_orders_dataset.csv",
    "products": "olist_products_dataset.csv",
    "reviews": "olist_order_reviews_dataset.csv",
}

CANDIDATE_KEYS = {
    "order_items": ["order_id", "order_item_id"],
    "orders": ["order_id"],
    "products": ["product_id"],
    "reviews": ["review_id"],
}

ORDER_ITEM_COLUMNS = [
    "order_id",
    "order_item_id",
    "product_id",
    "seller_id",
    "shipping_limit_date",
    "price",
    "freight_value",
]

IDENTIFIER_COLUMNS = [
    "order_id",
    "product_id",
    "seller_id",
]

MONETARY_COLUMNS = [
    "price",
    "freight_value",
]

ORDER_TIMESTAMP_COLUMNS = [
    "order_purchase_timestamp",
    "order_approved_at",
    "order_delivered_carrier_date",
    "order_delivered_customer_date",
    "order_estimated_delivery_date",
]

PRODUCT_SPECIFICATION_COLUMNS = [
    "product_weight_g",
    "product_length_cm",
    "product_height_cm",
    "product_width_cm",
    "product_name_lenght",
    "product_description_lenght",
    "product_photos_qty",
]

DATETIME_FORMAT = "%Y-%m-%d %H:%M:%S"

SOURCE_ROW_COLUMN = "source_row_id"

FINANCIAL_TOLERANCE = 0.01

INT64_MIN = -(2 ** 63)
INT64_MAX = 2 ** 63 - 1

EXPECTED_ORDER_ITEM_ROWS = 112_650

REFERENCE_TOTALS = {
    "price": 13_591_643.70,
    "freight_value": 2_251_909.54,
}

BLOCKING_FLAGS = [
    "invalid_order_id",
    "invalid_item_id",
    "invalid_product_id",
    "invalid_seller_id",
    "invalid_price",
    "invalid_freight",
    "duplicate_key",
]

WARNING_FLAGS = [
    "missing_shipping_deadline",
    "zero_price_warning",
]


# ============================================================
# GENERAL UTILITIES
# ============================================================

def print_section(title: str) -> None:
    """Print a consistently formatted section heading."""

    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def print_metrics(metrics: dict) -> None:
    """Print the contents of a metrics dictionary."""

    for metric, value in metrics.items():

        label = metric.replace("_", " ").capitalize()

        print(f"{label:<45}: {value}")


def status(passed: bool) -> str:
    """Return a readable validation status."""

    return "PASS" if passed else "FAIL"


def format_currency(value: float | None) -> str:
    """Format an available monetary value."""

    if value is None:
        return "Unavailable"

    return f"R${value:,.2f}"


def percentage(
    numerator: int | float,
    denominator: int | float,
) -> float | None:
    """Calculate a percentage with denominator protection."""

    if denominator == 0:
        return None

    return numerator / denominator * 100


def format_percentage(value: float | None) -> str:
    """Format a percentage or report it as unavailable."""

    if value is None:
        return "N/A"

    return f"{value:.2f}%"


def require_columns(
    df: pd.DataFrame,
    required_columns: list[str],
) -> None:
    """Ensure that required columns exist."""

    if not df.columns.is_unique:
        raise ValueError("DataFrame contains duplicate column labels.")

    missing_columns = (
        set(required_columns) - set(df.columns)
    )

    if missing_columns:

        raise ValueError(
            f"Required columns are missing: "
            f"{sorted(missing_columns)}"
        )


def blank_mask(series: pd.Series) -> pd.Series:
    """Identify empty or whitespace-only values."""

    return (
        series.astype("string")
        .str.strip()
        .eq("")
        .fillna(False)
    )


def invalid_identifier(series: pd.Series) -> pd.Series:
    """Identify missing or blank textual identifiers."""

    return series.isna() | blank_mask(series)


def convert_numeric(series: pd.Series) -> pd.Series:
    """Convert numeric values to nullable floating-point data."""

    return pd.to_numeric(
        series,
        errors="coerce",
    ).astype("Float64")


def convert_timestamp(series: pd.Series) -> pd.Series:
    """Parse timestamps using the expected source format."""

    return pd.to_datetime(
        series,
        format=DATETIME_FORMAT,
        errors="coerce",
    )


def count_conversion_failures(
    original: pd.Series,
    converted: pd.Series,
) -> int:
    """Count newly introduced missing values."""

    if not original.index.equals(converted.index):
        raise ValueError("Conversion index mismatch.")

    failed_mask = (
        original.notna()
        & converted.isna()
    )

    return int(failed_mask.sum())


# ============================================================
# TASK 1: DATA INGESTION
# ============================================================

def load_dataset(filename: str) -> pd.DataFrame:
    """Load a CSV while preserving textual source values."""

    file_path = RAW_DATA_DIR / filename

    if not file_path.is_file():

        raise FileNotFoundError(
            f"Required dataset not found: {file_path}"
        )

    return pd.read_csv(
        file_path,
        dtype="string",
        keep_default_na=False,
        na_values=[""],
    )


def load_all_datasets() -> dict[str, pd.DataFrame]:
    """Load every configured Olist dataset."""

    return {
        dataset_name: load_dataset(filename)
        for dataset_name, filename in DATASET_FILES.items()
    }


def print_dataset_inventory(
    datasets: dict[str, pd.DataFrame],
) -> None:
    """Display the dimensions of all loaded datasets."""

    print_section("1. DATASET INVENTORY")

    print(f"Pandas version: {pd.__version__}")

    print(
        f"\n{'Dataset':<20}"
        f"{'Records':>15}"
        f"{'Columns':>12}"
    )

    print("-" * 47)

    for name, df in datasets.items():

        rows, columns = df.shape

        print(
            f"{name:<20}"
            f"{rows:>15,}"
            f"{columns:>12,}"
        )


# ============================================================
# TASK 2: MISSING-VALUE PROFILING
# ============================================================

def profile_missing_values(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Generate a reusable column-level missing-value report."""

    blank_counts = {
        column: int(blank_mask(df[column]).sum())
        for column in df.columns
    }

    report = pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "missing_count": df.isna().sum(),
        "missing_pct": df.isna().mean() * 100,
        "non_null_count": df.notna().sum(),
        "blank_count": pd.Series(
            blank_counts,
            dtype="int64",
        ),
    })

    return report.sort_values(
        by="missing_pct",
        ascending=False,
    )


def print_missing_profile(
    name: str,
    df: pd.DataFrame,
) -> None:
    """Display missing-value information for one dataset."""

    print(f"\nDataset: {name}")
    print("-" * 70)

    report = profile_missing_values(df)

    print(report.round(2).to_string())

    incomplete_rows = df.isna().any(axis=1)

    total_missing_cells = int(
        df.isna().sum().sum()
    )

    incomplete_count = int(
        incomplete_rows.sum()
    )

    incomplete_pct = percentage(
        incomplete_count,
        len(df),
    )

    print(f"\nTotal missing cells: {total_missing_cells:,}")

    print(
        f"Rows containing missing values: "
        f"{incomplete_count:,}"
    )

    print(
        f"Percentage of incomplete rows: "
        f"{format_percentage(incomplete_pct)}"
    )


# ============================================================
# TASK 3A: ORDER MISSINGNESS
# ============================================================

def analyze_order_missingness(
    orders: pd.DataFrame,
) -> None:
    """Investigate operational timestamp completeness."""

    require_columns(
        orders,
        ["order_status"] + ORDER_TIMESTAMP_COLUMNS,
    )

    print("\nA. ORDER TIMESTAMP MISSINGNESS")
    print("-" * 70)

    # Preserve the original DataFrame.
    converted = orders.copy()

    for column in ORDER_TIMESTAMP_COLUMNS:

        converted[column] = convert_timestamp(
            orders[column]
        )

        failures = count_conversion_failures(
            orders[column],
            converted[column],
        )

        print(
            f"{column:<36}"
            f" Source missing: {orders[column].isna().sum():>6,}"
            f" | Failed conversions: {failures:>6,}"
        )

    order_status = converted["order_status"].astype("string")

    order_status = (
        order_status.mask(blank_mask(order_status), pd.NA)
        .fillna("Unknown")
    )

    missing_delivery = converted[
        "order_delivered_customer_date"
    ].isna()

    delivery_report = pd.crosstab(
        order_status,
        missing_delivery,
    )

    delivery_report = delivery_report.reindex(
        columns=[False, True],
        fill_value=0,
    )

    delivery_report.columns = [
        "delivery_timestamp_present",
        "delivery_timestamp_unavailable",
    ]

    delivery_report["total_orders"] = (
        delivery_report.sum(axis=1)
    )

    delivery_report["missing_delivery_pct"] = (
        delivery_report["delivery_timestamp_unavailable"]
        / delivery_report["total_orders"]
        * 100
    )

    print("\nDelivery timestamp availability by order status:")

    print(
        delivery_report.round(2).to_string()
    )

    delivered_missing = (
        order_status.eq("delivered")
        & missing_delivery
    )

    canceled_missing = (
        order_status.eq("canceled")
        & missing_delivery
    )

    print(
        f"\nDelivered orders without usable delivery timestamp: "
        f"{delivered_missing.sum():,}"
    )

    print(
        f"Canceled orders without usable delivery timestamp: "
        f"{canceled_missing.sum():,}"
    )

    print(
        "\nMissing operational timestamps may be expected "
        "for certain order statuses."
    )


# ============================================================
# TASK 3B: PRODUCT MISSINGNESS
# ============================================================

def analyze_product_missingness(
    products: pd.DataFrame,
) -> None:
    """Investigate missing product categories and specifications."""

    require_columns(
        products,
        ["product_category_name"]
        + PRODUCT_SPECIFICATION_COLUMNS,
    )

    print("\nB. PRODUCT SPECIFICATION MISSINGNESS")
    print("-" * 70)

    category = products["product_category_name"]

    missing_category = invalid_identifier(category)

    print(
        f"Products without category: "
        f"{missing_category.sum():,}"
    )

    print("\nProduct specification availability:")

    for column in PRODUCT_SPECIFICATION_COLUMNS:

        numeric_values = convert_numeric(
            products[column]
        )

        conversion_failures = (
            count_conversion_failures(
                products[column],
                numeric_values,
            )
        )

        nonfinite = (
            numeric_values.notna()
            & ~np.isfinite(numeric_values).fillna(False)
        )

        unavailable = (
            numeric_values.isna()
            | nonfinite
        )

        unavailable_count = int(
            unavailable.sum()
        )

        unavailable_pct = percentage(
            unavailable_count,
            len(products),
        )

        print(
            f"{column:<32}"
            f" Unavailable: {unavailable_count:>7,}"
            f" ({format_percentage(unavailable_pct):>8})"
            f" | Parse failures: {conversion_failures:,}"
        )

    # Missing-weight investigation by observed product category.
    weight = convert_numeric(
        products["product_weight_g"]
    )

    unavailable_weight = (
        ~np.isfinite(weight).fillna(False)
    )

    category_labels = (
        category.mask(missing_category, pd.NA)
        .fillna("Unknown")
    )

    weight_report = pd.crosstab(
        category_labels,
        unavailable_weight,
    )

    weight_report = weight_report.reindex(
        columns=[False, True],
        fill_value=0,
    )

    weight_report.columns = [
        "available_weight",
        "unavailable_weight",
    ]

    weight_report["total_products"] = (
        weight_report.sum(axis=1)
    )

    weight_report["missing_weight_pct"] = (
        weight_report["unavailable_weight"]
        / weight_report["total_products"]
        * 100
    )

    weight_report = weight_report.sort_values(
        "missing_weight_pct",
        ascending=False,
    )

    print("\nCategories with unavailable product weights:")

    affected_categories = weight_report.loc[
        weight_report["unavailable_weight"] > 0
    ]

    if affected_categories.empty:

        print("No unavailable product weights detected.")

    else:

        print(
            affected_categories.round(2)
            .head(15)
            .to_string()
        )

    print(
        "\nProduct specifications have not been imputed."
    )


# ============================================================
# TASK 3C: REVIEW MISSINGNESS
# ============================================================

def analyze_review_missingness(
    reviews: pd.DataFrame,
) -> None:
    """Investigate rating and written-comment availability."""

    require_columns(
        reviews,
        ["review_score", "review_comment_message"],
    )

    print("\nC. REVIEW INFORMATION COVERAGE")
    print("-" * 70)

    original_scores = reviews["review_score"]

    scores = convert_numeric(original_scores)

    # Valid ratings must be whole numbers from 1 through 5.
    valid_score_mask = (
        scores.isin([1, 2, 3, 4, 5])
    )

    comments = reviews["review_comment_message"]

    has_comment = (
        comments.notna()
        & ~blank_mask(comments)
    )

    rating_without_comment = (
        valid_score_mask
        & ~has_comment
    )

    invalid_score_mask = (
        original_scores.notna()
        & ~valid_score_mask
    )

    comment_count = int(
        has_comment.sum()
    )

    comment_coverage = percentage(
        comment_count,
        len(reviews),
    )

    metrics = {
        "total_review_records": len(reviews),
        "records_with_source_scores":
            int(original_scores.notna().sum()),
        "records_with_valid_scores":
            int(valid_score_mask.sum()),
        "invalid_present_scores":
            int(invalid_score_mask.sum()),
        "score_conversion_failures":
            count_conversion_failures(
                original_scores,
                scores,
            ),
        "records_with_written_comments":
            comment_count,
        "written_comment_coverage":
            format_percentage(comment_coverage),
        "valid_ratings_without_comments":
            int(rating_without_comment.sum()),
    }

    print_metrics(metrics)

    all_valid_scores = scores.loc[
        valid_score_mask
    ]

    written_review_scores = scores.loc[
        valid_score_mask & has_comment
    ]

    print("\nRating population comparison:")

    if not all_valid_scores.empty:

        print(
            f"Average of all valid ratings: "
            f"{all_valid_scores.mean():.2f}"
        )

    else:

        print("Average of all valid ratings: N/A")

    if not written_review_scores.empty:

        print(
            f"Average rating among written reviews: "
            f"{written_review_scores.mean():.2f}"
        )

    else:

        print("Average rating among written reviews: N/A")

    print(
        "\nMissing written comments do not automatically "
        "invalidate numerical ratings."
    )


# ============================================================
# TASK 4: EXACT DUPLICATE ANALYSIS
# ============================================================

def profile_exact_duplicates(
    df: pd.DataFrame,
) -> dict:
    """Calculate exact duplicate occurrence and group statistics."""

    redundant_mask = df.duplicated(
        keep="first"
    )

    participating_mask = df.duplicated(
        keep=False
    )

    participating_rows = df.loc[
        participating_mask
    ]

    duplicate_groups = len(
        participating_rows.drop_duplicates()
    )

    return {
        "total_records": len(df),
        "redundant_occurrences":
            int(redundant_mask.sum()),
        "participating_records":
            int(participating_mask.sum()),
        "exact_duplicate_groups":
            duplicate_groups,
    }


# ============================================================
# SAFE INTEGER AND ORDER-ITEM TYPE CONVERSION
# ============================================================

def parse_item_sequence(value) -> int | None:
    """Parse a whole number without fractional truncation."""

    if pd.isna(value):
        return None

    try:

        number = Decimal(str(value))

        if not number.is_finite():
            return None

        if number != number.to_integral_value():
            return None

        if not INT64_MIN <= number <= INT64_MAX:
            return None

        return int(number)

    except (InvalidOperation, ValueError):
        return None


def convert_item_sequences(
    series: pd.Series,
) -> pd.Series:
    """Convert item sequences into nullable signed integers."""

    values = [
        parse_item_sequence(value)
        for value in series
    ]

    return pd.Series(
        pd.array(values, dtype="Int64"),
        index=series.index,
        name=series.name,
    )


def convert_order_items(
    raw_df: pd.DataFrame,
    *,
    report: bool = False,
) -> pd.DataFrame:
    """Convert order-item columns into analytical data types."""

    require_columns(
        raw_df,
        ORDER_ITEM_COLUMNS,
    )

    df = raw_df.copy()

    for column in IDENTIFIER_COLUMNS:

        df[column] = (
            raw_df[column].astype("string")
        )

    df["order_item_id"] = convert_item_sequences(
        raw_df["order_item_id"]
    )

    for column in MONETARY_COLUMNS:

        df[column] = convert_numeric(
            raw_df[column]
        )

    df["shipping_limit_date"] = convert_timestamp(
        raw_df["shipping_limit_date"]
    )

    if report:

        print("\nOrder-item conversion audit:")

        for column in ORDER_ITEM_COLUMNS:

            original_missing = int(
                raw_df[column].isna().sum()
            )

            final_missing = int(
                df[column].isna().sum()
            )

            failures = count_conversion_failures(
                raw_df[column],
                df[column],
            )

            print(
                f"{column:<25}"
                f" Original missing: {original_missing:>6,}"
                f" | Failed: {failures:>6,}"
                f" | Final missing: {final_missing:>6,}"
            )

    return df


# ============================================================
# TASK 5: CANDIDATE KEY VALIDATION
# ============================================================

def invalid_key_mask(
    df: pd.DataFrame,
    key_columns: list[str],
) -> pd.Series:
    """Identify rows containing invalid business-key components."""

    require_columns(df, key_columns)

    invalid = pd.Series(
        False,
        index=df.index,
        dtype=bool,
    )

    for column in key_columns:

        if column == "order_item_id":

            item_sequence = convert_item_sequences(
                df[column]
            )

            column_invalid = (
                item_sequence.isna()
                | (item_sequence <= 0).fillna(False)
            )

        else:

            column_invalid = invalid_identifier(
                df[column]
            )

        invalid = (
            invalid | column_invalid
        ).fillna(False)

    return invalid


def profile_candidate_key(
    df: pd.DataFrame,
    key_columns: list[str],
) -> dict:
    """Evaluate candidate-key completeness and uniqueness."""

    require_columns(df, key_columns)

    working = df.copy()

    if "order_item_id" in key_columns:

        working["order_item_id"] = convert_item_sequences(
            working["order_item_id"]
        )

    missing_key_components = (
        working[key_columns]
        .isna()
        .any(axis=1)
    )

    blank_key_components = pd.Series(
        False,
        index=working.index,
        dtype=bool,
    )

    for column in key_columns:

        if column != "order_item_id":

            blank_key_components |= blank_mask(
                working[column]
            )

    invalid = invalid_key_mask(
        working,
        key_columns,
    )

    valid_keys = working.loc[
        ~invalid,
        key_columns,
    ]

    participating_mask = valid_keys.duplicated(
        subset=key_columns,
        keep=False,
    )

    redundant_mask = valid_keys.duplicated(
        subset=key_columns,
        keep="first",
    )

    duplicate_groups = len(
        valid_keys.loc[participating_mask]
        .drop_duplicates()
    )

    complete_and_valid = not bool(
        invalid.any()
    )

    unique_among_valid = not bool(
        participating_mask.any()
    )

    return {
        "candidate_key": ", ".join(key_columns),
        "total_records": len(working),
        "rows_with_missing_key_components":
            int(missing_key_components.sum()),
        "rows_with_blank_key_components":
            int(blank_key_components.sum()),
        "invalid_key_records":
            int(invalid.sum()),
        "valid_key_records":
            len(valid_keys),
        "duplicate_key_records":
            int(participating_mask.sum()),
        "redundant_key_occurrences":
            int(redundant_mask.sum()),
        "duplicate_key_groups":
            duplicate_groups,
        "complete_and_valid":
            complete_and_valid,
        "unique_among_valid_keys":
            unique_among_valid,
        "candidate_key_valid":
            complete_and_valid and unique_among_valid,
    }


def complete_duplicate_key_mask(
    df: pd.DataFrame,
) -> pd.Series:
    """Flag duplicate order-item keys only among valid keys."""

    keys = CANDIDATE_KEYS["order_items"]

    invalid = invalid_key_mask(
        df,
        keys,
    )

    result = pd.Series(
        False,
        index=df.index,
        dtype=bool,
    )

    valid_keys = df.loc[
        ~invalid,
        keys,
    ]

    result.loc[valid_keys.index] = (
        valid_keys.duplicated(
            subset=keys,
            keep=False,
        )
    )

    return result


# ============================================================
# TASK 6: BUSINESS QUALITY FLAGS
# ============================================================

def invalid_monetary_mask(
    series: pd.Series,
) -> pd.Series:
    """Identify missing, nonfinite, or negative monetary values."""

    finite = np.isfinite(
        series
    ).fillna(False)

    negative = (
        series < 0
    ).fillna(False)

    return (
        series.isna()
        | ~finite
        | negative
    ).fillna(False)


def create_quality_flags(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Add independent Boolean quality indicators."""

    require_columns(
        df,
        ORDER_ITEM_COLUMNS,
    )

    result = df.copy()

    result["invalid_order_id"] = invalid_identifier(
        result["order_id"]
    )

    result["invalid_item_id"] = (
        result["order_item_id"].isna()
        | (result["order_item_id"] <= 0).fillna(False)
    )

    result["invalid_product_id"] = invalid_identifier(
        result["product_id"]
    )

    result["invalid_seller_id"] = invalid_identifier(
        result["seller_id"]
    )

    result["invalid_price"] = invalid_monetary_mask(
        result["price"]
    )

    result["invalid_freight"] = invalid_monetary_mask(
        result["freight_value"]
    )

    result["missing_shipping_deadline"] = (
        result["shipping_limit_date"].isna()
    )

    result["zero_price_warning"] = (
        result["price"].eq(0).fillna(False)
    )

    result["duplicate_key"] = (
        complete_duplicate_key_mask(result)
    )

    return result


# ============================================================
# TASK 7: CLEANING AND QUARANTINE
# ============================================================

def clean_order_items(
    raw_df: pd.DataFrame,
    *,
    report: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Separate clean, redundant, and quarantined order items."""

    require_columns(
        raw_df,
        ORDER_ITEM_COLUMNS,
    )

    # Use a strict schema for this particular cleaning policy.
    if set(raw_df.columns) != set(ORDER_ITEM_COLUMNS):

        raise ValueError(
            "Unexpected order-item columns detected. "
            "Review the schema before deduplication."
        )

    # Preserve source position independently of the original index.
    source = raw_df.reset_index(drop=True).copy()

    source[SOURCE_ROW_COLUMN] = range(
        len(source)
    )

    # Detect exact duplicates before type conversion.
    # Never include the unique source row identifier.
    redundant_mask = source.duplicated(
        subset=ORDER_ITEM_COLUMNS,
        keep="first",
    )

    # Convert all records so financial reconciliation uses
    # consistent types across every final population.
    converted = convert_order_items(
        source,
        report=report,
    )

    # Initially profile quality flags for all source observations.
    flagged = create_quality_flags(
        converted
    )

    # Separate redundant source copies.
    redundant_df = flagged.loc[
        redundant_mask
    ].copy()

    redundant_df["quality_status"] = "redundant"

    redundant_df["quality_reason"] = (
        "exact_duplicate_copy"
    )

    # Retain one representative per exact source-row pattern.
    remaining_df = flagged.loc[
        ~redundant_mask
    ].copy()

    # Recalculate duplicate keys AFTER exact deduplication.
    remaining_df["duplicate_key"] = (
        complete_duplicate_key_mask(
            remaining_df
        )
    )

    # A record is quarantined if ANY blocking rule is true.
    quarantine_mask = remaining_df[
        BLOCKING_FLAGS
    ].any(axis=1)

    quarantined_df = remaining_df.loc[
        quarantine_mask
    ].copy()

    clean_df = remaining_df.loc[
        ~quarantine_mask
    ].copy()

    # Preserve all applicable blocking reasons.
    quarantined_df["quality_status"] = (
        "quarantined"
    )

    quarantined_df["quality_reason"] = [
        ", ".join(
            flag
            for flag in BLOCKING_FLAGS
            if bool(row[flag])
        )
        for _, row in quarantined_df[
            BLOCKING_FLAGS
        ].iterrows()
    ]

    clean_df["quality_status"] = "clean"

    clean_df["quality_reason"] = (
        "eligible_under_current_policy"
    )

    # Do not reset these indexes or overwrite source identifiers.

    return (
        clean_df,
        redundant_df,
        quarantined_df,
    )


# ============================================================
# TASK 8: FINANCIAL AND RECORD RECONCILIATION
# ============================================================

def monetary_profile(
    series: pd.Series,
) -> dict:
    """Describe observed finite monetary values and coverage."""

    values = convert_numeric(series)

    finite_mask = np.isfinite(
        values
    ).fillna(False)

    finite_values = values.loc[
        finite_mask
    ]

    observed_count = len(finite_values)

    unavailable_count = (
        len(values) - observed_count
    )

    if len(values) == 0:

        # An empty population contributes zero observed value.
        subtotal = 0.0

    elif observed_count == 0:

        # A nonempty population contains only unavailable values.
        subtotal = None

    else:

        subtotal = fsum(
            float(value)
            for value in finite_values
        )

    return {
        "records": len(values),
        "observed_count": observed_count,
        "unavailable_count": unavailable_count,
        "observed_subtotal": subtotal,
        "complete": unavailable_count == 0,
    }


def calculate_observed_total(
    series: pd.Series,
) -> float | None:
    """Return the observed finite subtotal, if available."""

    return monetary_profile(
        series
    )["observed_subtotal"]


def observed_contribution(profile: dict) -> float:
    """Return a contribution to observed-value reconciliation."""

    if profile["observed_count"] == 0:

        # No observed values contribute to the observed sum.
        # This does not imply that unknown actual amounts are zero.
        return 0.0

    return float(
        profile["observed_subtotal"]
    )


def reconcile_cleaning(
    original_df: pd.DataFrame,
    clean_df: pd.DataFrame,
    redundant_df: pd.DataFrame,
    quarantined_df: pd.DataFrame,
) -> dict:
    """Reconcile source identity, monetary values, and coverage."""

    print_section("8. CLEANING RECONCILIATION")

    populations = {
        "clean": clean_df,
        "redundant": redundant_df,
        "quarantined": quarantined_df,
    }

    final_rows = sum(
        len(df)
        for df in populations.values()
    )

    record_reconciliation = (
        len(original_df) == final_rows
    )

    # Reassemble all final populations.
    combined = pd.concat(
        list(populations.values()),
        ignore_index=True,
    )

    final_ids = combined[SOURCE_ROW_COLUMN]

    expected_ids = set(
        range(len(original_df))
    )

    source_identity_reconciliation = (
        final_ids.notna().all()
        and final_ids.is_unique
        and set(final_ids.tolist()) == expected_ids
    )

    checks = {
        "record_reconciliation":
            record_reconciliation,
        "source_identity_reconciliation":
            bool(source_identity_reconciliation),
    }

    monetary_results = {}

    for column in MONETARY_COLUMNS:

        profiles = {
            "original": monetary_profile(
                original_df[column]
            )
        }

        for name, df in populations.items():

            profiles[name] = monetary_profile(
                df[column]
            )

        original_contribution = observed_contribution(
            profiles["original"]
        )

        final_contribution = fsum(
            observed_contribution(profiles[name])
            for name in populations
        )

        value_reconciliation = isclose(
            original_contribution,
            final_contribution,
            rel_tol=0,
            abs_tol=FINANCIAL_TOLERANCE,
        )

        coverage_reconciliation = (
            profiles["original"]["observed_count"]
            == sum(
                profiles[name]["observed_count"]
                for name in populations
            )
            and
            profiles["original"]["unavailable_count"]
            == sum(
                profiles[name]["unavailable_count"]
                for name in populations
            )
        )

        # Compare monetary values at their original source positions.
        row_value_reconciliation = False

        if source_identity_reconciliation:

            expected = convert_numeric(
                original_df[column].reset_index(drop=True)
            )

            actual = (
                combined
                .set_index(SOURCE_ROW_COLUMN)
                .sort_index()[column]
            )

            actual = convert_numeric(actual)

            equal_values = (
                expected.eq(actual)
                | (
                    expected.isna()
                    & actual.isna()
                )
            ).fillna(False)

            row_value_reconciliation = bool(
                equal_values.all()
            )

        checks[f"{column}_value_reconciliation"] = (
            value_reconciliation
        )

        checks[f"{column}_coverage_reconciliation"] = (
            coverage_reconciliation
        )

        checks[f"{column}_row_value_reconciliation"] = (
            row_value_reconciliation
        )

        monetary_results[column] = profiles

        print(f"\nMonetary column: {column}")

        print(
            f"{'Population':<15}"
            f"{'Observed subtotal':>22}"
            f"{'Finite values':>15}"
            f"{'Unavailable':>15}"
        )

        print("-" * 67)

        for name, profile in profiles.items():

            print(
                f"{name:<15}"
                f"{format_currency(profile['observed_subtotal']):>22}"
                f"{profile['observed_count']:>15,}"
                f"{profile['unavailable_count']:>15,}"
            )

        if not profiles["original"]["complete"]:

            print(
                "WARNING: The complete original monetary "
                "total is unknown."
            )

    print("\nReconciliation checks:")

    for name, passed in checks.items():

        label = name.replace("_", " ").capitalize()

        print(f"{label:<48}: {status(passed)}")

    return {
        "checks": checks,
        "monetary_results": monetary_results,
        "all_passed": all(checks.values()),
    }


# ============================================================
# TASK 9: FINAL DATA QUALITY REPORT
# ============================================================

def print_cleaning_results(
    original_df: pd.DataFrame,
    clean_df: pd.DataFrame,
    redundant_df: pd.DataFrame,
    quarantined_df: pd.DataFrame,
) -> None:
    """Report record populations and quality-rule violations."""

    print_section("6. ORDER-ITEM CLEANING RESULTS")

    print(f"Original records: {len(original_df):,}")
    print(f"Clean records: {len(clean_df):,}")
    print(f"Redundant records: {len(redundant_df):,}")
    print(f"Quarantined records: {len(quarantined_df):,}")

    retention_rate = percentage(
        len(clean_df),
        len(original_df),
    )

    print(
        f"Record retention rate: "
        f"{format_percentage(retention_rate)}"
    )

    print("\nBlocking quality flags among quarantined records:")

    for flag in BLOCKING_FLAGS:

        count = int(
            quarantined_df[flag].sum()
        )

        print(f"{flag:<40}: {count:,}")

    print("\nNonblocking warnings among retained records:")

    for flag in WARNING_FLAGS:

        count = int(
            clean_df[flag].sum()
        )

        print(f"{flag:<40}: {count:,}")

    print(
        "\nQuality flags can overlap. Individual rule "
        "counts are not unique affected-record counts."
    )

    if not quarantined_df.empty:

        print("\nSample quarantined records:")

        display_columns = [
            SOURCE_ROW_COLUMN,
            "order_id",
            "order_item_id",
            "price",
            "quality_reason",
        ]

        print(
            quarantined_df[display_columns]
            .head(10)
            .to_string(index=False)
        )


def print_financial_impact(
    original_df: pd.DataFrame,
    clean_df: pd.DataFrame,
    redundant_df: pd.DataFrame,
    quarantined_df: pd.DataFrame,
) -> None:
    """Report observed monetary values retained and excluded."""

    print_section("7. FINANCIAL IMPACT")

    excluded_df = pd.concat(
        [redundant_df, quarantined_df],
        ignore_index=True,
    )

    for column in MONETARY_COLUMNS:

        original = monetary_profile(
            original_df[column]
        )

        retained = monetary_profile(
            clean_df[column]
        )

        excluded = monetary_profile(
            excluded_df[column]
        )

        original_total = original["observed_subtotal"]
        retained_total = retained["observed_subtotal"]
        excluded_total = excluded["observed_subtotal"]

        print(f"\nFinancial field: {column}")

        print(
            f"Original observed subtotal: "
            f"{format_currency(original_total)}"
        )

        print(
            f"Clean observed subtotal: "
            f"{format_currency(retained_total)}"
        )

        print(
            f"Excluded observed subtotal: "
            f"{format_currency(excluded_total)}"
        )

        print(
            f"Original unavailable values: "
            f"{original['unavailable_count']:,}"
        )

        # Interpret value retention only for a suitable denominator
        # and a nonnegative observed source population.
        source_values = convert_numeric(
            original_df[column]
        )

        has_negative_values = bool(
            source_values.lt(0)
            .fillna(False)
            .any()
        )

        if (
            original_total is not None
            and original_total > 0
            and retained_total is not None
            and not has_negative_values
        ):

            retained_pct = percentage(
                retained_total,
                original_total,
            )

            print(
                f"Observed value retention: "
                f"{format_percentage(retained_pct)}"
            )

        else:

            print(
                "Observed value retention: "
                "N/A under current interpretation rules"
            )

        if not original["complete"]:

            print(
                "The complete original financial "
                "total is unavailable."
            )


def compare_historical_references(
    original_df: pd.DataFrame,
) -> None:
    """Compare the original dataset with established benchmarks."""

    print("\nHistorical Olist reference comparison:")

    print(
        f"Expected order-item records: "
        f"{EXPECTED_ORDER_ITEM_ROWS:,}"
    )

    print(
        f"Record count comparison: "
        f"{status(len(original_df) == EXPECTED_ORDER_ITEM_ROWS)}"
    )

    for column, reference in REFERENCE_TOTALS.items():

        profile = monetary_profile(
            original_df[column]
        )

        total = profile["observed_subtotal"]

        matched = (
            profile["complete"]
            and total is not None
            and isclose(
                total,
                reference,
                rel_tol=0,
                abs_tol=FINANCIAL_TOLERANCE,
            )
        )

        print(
            f"{column:<20}: "
            f"{format_currency(total):>20} "
            f"| Reference: {format_currency(reference)} "
            f"| {status(matched)}"
        )


def print_quality_summary(
    clean_df: pd.DataFrame,
    redundant_df: pd.DataFrame,
    quarantined_df: pd.DataFrame,
    reconciliation: dict,
) -> None:
    """Display the final cleaning and reconciliation summary."""

    print_section("9. FINAL DATA QUALITY SUMMARY")

    clean_key_report = profile_candidate_key(
        clean_df,
        CANDIDATE_KEYS["order_items"],
    )

    clean_has_no_blocking_issues = not bool(
        clean_df[BLOCKING_FLAGS]
        .any(axis=1)
        .any()
    )

    warning_count = int(
        clean_df[WARNING_FLAGS]
        .any(axis=1)
        .sum()
    )

    checks = {
        "clean_candidate_key_valid":
            clean_key_report["candidate_key_valid"],
        "no_blocking_issues_in_clean_data":
            clean_has_no_blocking_issues,
        "all_reconciliation_checks_passed":
            reconciliation["all_passed"],
    }

    print_metrics({
        name: status(passed)
        for name, passed in checks.items()
    })

    print(f"\nClean records: {len(clean_df):,}")
    print(f"Redundant records: {len(redundant_df):,}")
    print(f"Quarantined records: {len(quarantined_df):,}")
    print(f"Retained records with warnings: {warning_count:,}")

    if not all(checks.values()):

        print("\nOVERALL STATUS: RECONCILIATION OR VALIDATION FAILED")

    elif clean_df.empty:

        print("\nOVERALL STATUS: NO ELIGIBLE ANALYTICAL RECORDS")

    elif not quarantined_df.empty:

        print("\nOVERALL STATUS: CLEAN POPULATION VALIDATED")
        print("Quarantined records require further investigation.")

    elif warning_count > 0:

        print("\nOVERALL STATUS: PASS WITH REVIEW WARNINGS")

    else:

        print("\nOVERALL STATUS: PASS")

    print(
        "\nValidation applies only to the implemented rules "
        "and the stated analytical cleaning policy."
    )

    print("Original source files remain unchanged.")


# ============================================================
# TASK 10: AUTOMATED TESTING
# ============================================================

def build_test_dataset() -> pd.DataFrame:
    """Construct a dataset containing known quality problems."""

    return pd.DataFrame({
        "order_id": [
            "A001",
            "A002",
            "A002",
            "A003",
            "A003",
            None,
            "A005",
            "A006",
        ],
        "order_item_id": [
            1, 1, 1, 1, 1, 1, 1, 1,
        ],
        "product_id": [
            "P001", "P002", "P002", "P003",
            "P003", "P004", "P005", "P006",
        ],
        "seller_id": ["S001"] * 8,
        "shipping_limit_date": [
            "2018-01-15 12:00:00"
        ] * 8,
        "price": [
            100, 200, 200, 150,
            180, 90, None, 50,
        ],
        "freight_value": [
            10, 20, 20, 15,
            15, 10, 5, 5,
        ],
    }).astype("string")


def run_quality_tests() -> None:
    """Verify expected behavior using controlled sample data."""

    print_section("AUTOMATED DATA QUALITY TESTS")

    test_df = build_test_dataset()

    original_snapshot = test_df.copy(deep=True)

    # Test 1: Missing-value profiling.
    missing_report = profile_missing_values(
        test_df
    )

    assert missing_report.loc[
        "price", "missing_count"
    ] == 1

    # Test 2: Exact duplicate detection.
    duplicate_report = profile_exact_duplicates(
        test_df
    )

    assert duplicate_report[
        "redundant_occurrences"
    ] == 1

    assert duplicate_report[
        "participating_records"
    ] == 2

    assert duplicate_report[
        "exact_duplicate_groups"
    ] == 1

    # Test 3: Candidate-key validation.
    key_report = profile_candidate_key(
        test_df,
        CANDIDATE_KEYS["order_items"],
    )

    assert key_report[
        "invalid_key_records"
    ] == 1

    assert key_report[
        "duplicate_key_records"
    ] == 4

    assert not key_report[
        "candidate_key_valid"
    ]

    # Test 4: Cleaning population counts.
    clean_df, redundant_df, quarantined_df = (
        clean_order_items(test_df)
    )

    assert len(clean_df) == 3
    assert len(redundant_df) == 1
    assert len(quarantined_df) == 4

    # Test 5: Exact source-row classification.
    assert set(
        clean_df[SOURCE_ROW_COLUMN]
    ) == {0, 1, 7}

    assert set(
        redundant_df[SOURCE_ROW_COLUMN]
    ) == {2}

    assert set(
        quarantined_df[SOURCE_ROW_COLUMN]
    ) == {3, 4, 5, 6}

    # Test 6: Observed financial values.
    expected_subtotals = {
        "original": (test_df, 970.0, 100.0),
        "clean": (clean_df, 350.0, 35.0),
        "redundant": (redundant_df, 200.0, 20.0),
        "quarantined": (quarantined_df, 420.0, 45.0),
    }

    for name, values in expected_subtotals.items():

        population, expected_price, expected_freight = values

        actual_price = calculate_observed_total(
            population["price"]
        )

        actual_freight = calculate_observed_total(
            population["freight_value"]
        )

        assert actual_price is not None
        assert actual_freight is not None

        assert isclose(
            actual_price,
            expected_price,
            rel_tol=0,
            abs_tol=FINANCIAL_TOLERANCE,
        ), f"{name}: merchandise subtotal mismatch"

        assert isclose(
            actual_freight,
            expected_freight,
            rel_tol=0,
            abs_tol=FINANCIAL_TOLERANCE,
        ), f"{name}: freight subtotal mismatch"

    # Test 7: Complete reconciliation.
    reconciliation = reconcile_cleaning(
        test_df,
        clean_df,
        redundant_df,
        quarantined_df,
    )

    assert reconciliation["all_passed"]

    # Test 8: The original DataFrame was not modified.
    pd.testing.assert_frame_equal(
        test_df,
        original_snapshot,
    )

    # Test 9: Empty and unknown monetary populations.
    empty_series = pd.Series(
        [],
        dtype="Float64",
    )

    unknown_series = pd.Series(
        [None, np.inf],
        dtype="Float64",
    )

    assert calculate_observed_total(
        empty_series
    ) == 0.0

    assert calculate_observed_total(
        unknown_series
    ) is None

    # Test 10: Equivalent integer representations.
    integer_variants = pd.Series(
        ["1", "1.0", "2.5", "invalid", "-3", "0"],
        dtype="string",
    )

    converted = convert_item_sequences(
        integer_variants
    )

    assert converted.iloc[0] == 1
    assert converted.iloc[1] == 1
    assert pd.isna(converted.iloc[2])
    assert pd.isna(converted.iloc[3])
    assert converted.iloc[4] == -3
    assert converted.iloc[5] == 0

    # Test 11: Conflicts revealed after type normalization.
    normalized_conflict = (
        test_df.iloc[[0, 0]]
        .reset_index(drop=True)
        .copy()
    )

    normalized_conflict.loc[
        1, "order_item_id"
    ] = "1.0"

    clean, redundant, quarantined = clean_order_items(
        normalized_conflict
    )

    assert len(clean) == 0
    assert len(redundant) == 0
    assert len(quarantined) == 2

    # Test 12: Nonblocking warnings remain in clean data.
    warning_test = test_df.iloc[[0]].copy()

    warning_test.loc[:, "shipping_limit_date"] = "invalid"
    warning_test.loc[:, "price"] = "0"

    clean, redundant, quarantined = clean_order_items(
        warning_test
    )

    assert len(clean) == 1
    assert len(redundant) == 0
    assert len(quarantined) == 0

    assert bool(
        clean["missing_shipping_deadline"].iloc[0]
    )

    assert bool(
        clean["zero_price_warning"].iloc[0]
    )

    print_section("AUTOMATED TEST RESULTS")

    print("All 12 test groups passed successfully.")


# ============================================================
# MAIN ANALYTICAL WORKFLOW
# ============================================================

def main() -> None:
    """Execute the complete Olist data quality investigation."""

    print("=" * 70)
    print("OLIST E-COMMERCE DATA QUALITY ANALYSIS")
    print("=" * 70)

    # Task 1: Load datasets.
    datasets = load_all_datasets()

    print_dataset_inventory(datasets)

    # Task 2: Profile missing values.
    print_section("2. MISSING-VALUE PROFILES")

    for name, df in datasets.items():

        print_missing_profile(
            name,
            df,
        )

    # Task 3: Investigate business-specific missingness.
    print_section("3. BUSINESS-SPECIFIC MISSINGNESS")

    analyze_order_missingness(
        datasets["orders"]
    )

    analyze_product_missingness(
        datasets["products"]
    )

    analyze_review_missingness(
        datasets["reviews"]
    )

    # Task 4: Profile exact source duplicates.
    print_section("4. EXACT DUPLICATE ANALYSIS")

    for name, df in datasets.items():

        print(f"\nDataset: {name}")

        print_metrics(
            profile_exact_duplicates(df)
        )

    # Task 5: Investigate candidate business keys.
    print_section("5. CANDIDATE KEY VALIDATION")

    for name, df in datasets.items():

        print(f"\nDataset: {name}")

        print_metrics(
            profile_candidate_key(
                df,
                CANDIDATE_KEYS[name],
            )
        )

    # Tasks 6 and 7: Clean and quarantine order items.
    original_items = datasets["order_items"]

    clean_df, redundant_df, quarantined_df = (
        clean_order_items(
            original_items,
            report=True,
        )
    )

    print_cleaning_results(
        original_items,
        clean_df,
        redundant_df,
        quarantined_df,
    )

    # Task 8: Measure financial impact and reconcile.
    print_financial_impact(
        original_items,
        clean_df,
        redundant_df,
        quarantined_df,
    )

    reconciliation = reconcile_cleaning(
        original_items,
        clean_df,
        redundant_df,
        quarantined_df,
    )

    compare_historical_references(
        original_items
    )

    # Task 9: Final report.
    print_quality_summary(
        clean_df,
        redundant_df,
        quarantined_df,
        reconciliation,
    )


# ============================================================
# PROGRAM ENTRY POINT
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Olist data quality analyzer"
    )

    parser.add_argument(
        "--test",
        action="store_true",
        help="Run controlled data quality tests instead of Olist analysis.",
    )

    args = parser.parse_args()

    if args.test:

        run_quality_tests()

    else:

        main()
