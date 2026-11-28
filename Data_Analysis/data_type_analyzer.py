
"""Analyze and validate data types in the Olist order-items dataset."""

from pathlib import Path
from math import isclose
from decimal import Decimal, InvalidOperation

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION CONSTANTS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

FILE_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "olist_order_items_dataset.csv"
)

EXPECTED_COLUMNS = [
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

EXPECTED_DTYPES = {
    "order_id": "string",
    "order_item_id": "Int64",
    "product_id": "string",
    "seller_id": "string",
    "price": "Float64",
    "freight_value": "Float64",
}

DATETIME_FORMAT = "%Y-%m-%d %H:%M:%S"

EXPECTED_ROWS = 112_650

REFERENCE_MERCHANDISE_VALUE = 13_591_643.70
REFERENCE_FREIGHT_VALUE = 2_251_909.54

REFERENCE_COMBINED_VALUE = (
    REFERENCE_MERCHANDISE_VALUE
    + REFERENCE_FREIGHT_VALUE
)

FINANCIAL_TOLERANCE = 0.01

BYTES_PER_MIB = 1024 ** 2

INT64_MIN = -(2 ** 63)
INT64_MAX = 2 ** 63 - 1


# ============================================================
# REPORTING UTILITIES
# ============================================================

def print_section(title: str) -> None:
    """Display a consistently formatted report heading."""

    print()
    print("=" * 65)
    print(title)
    print("=" * 65)


def status(passed: bool) -> str:
    """Return a readable validation status."""

    return "PASS" if passed else "FAIL"


# ============================================================
# TASK 1: INITIAL DATASET INSPECTION
# ============================================================

def inspect_dataset(df: pd.DataFrame) -> None:
    """Display the structure and inferred types of a dataset."""

    print_section("1. INITIAL DATASET INSPECTION")

    rows, columns = df.shape

    print(f"Pandas version: {pd.__version__}")
    print(f"Total records: {rows:,}")
    print(f"Total columns: {columns}")

    print("\nColumn names:")

    for column in df.columns:
        print(f"  - {column}")

    print("\nFirst five records:")
    print(df.head().to_string(index=False))

    print("\nInferred data types:")
    print(df.dtypes)

    print("\nNon-null counts:")
    print(df.count())

    print("\nDataFrame information:")
    df.info(memory_usage="deep", show_counts=True)

    memory_bytes = df.memory_usage(deep=True).sum()
    memory_mib = memory_bytes / BYTES_PER_MIB

    print("\nEstimated memory usage:")
    print(f"Total bytes: {memory_bytes:,}")
    print(f"Total MiB: {memory_mib:.2f}")


# ============================================================
# TASK 2: DATASET SCHEMA VALIDATION
# ============================================================

def validate_schema(df: pd.DataFrame) -> None:
    """Verify that all required columns exist."""

    print_section("2. DATASET SCHEMA VALIDATION")

    expected = set(EXPECTED_COLUMNS)
    actual = set(df.columns)

    missing_columns = expected - actual
    unexpected_columns = actual - expected

    print(f"Expected columns: {len(expected)}")
    print(f"Actual columns: {len(actual)}")
    print(f"Missing columns: {sorted(missing_columns)}")
    print(f"Unexpected columns: {sorted(unexpected_columns)}")

    if missing_columns:
        raise ValueError(
            f"Required columns are missing: "
            f"{sorted(missing_columns)}"
        )

    if unexpected_columns:
        print(
            "WARNING: Unexpected columns detected. "
            "They will be retained for investigation."
        )

    print("Required column validation: PASS")


# ============================================================
# TASK 6: REUSABLE CONVERSION AUDITING
# ============================================================

def audit_conversion(
    original: pd.Series,
    converted: pd.Series,
    column_name: str,
) -> dict:
    """Compare original and converted values."""

    if not original.index.equals(converted.index):
        raise ValueError(
            f"Index mismatch during conversion of {column_name}"
        )

    original_missing_mask = original.isna()
    final_missing_mask = converted.isna()

    failed_mask = (
        original.notna()
        & converted.isna()
    )

    successful_mask = (
        original.notna()
        & converted.notna()
    )

    report = {
        "original_missing": int(original_missing_mask.sum()),
        "failed_conversions": int(failed_mask.sum()),
        "final_missing": int(final_missing_mask.sum()),
        "successful_conversions": int(successful_mask.sum()),
    }

    print(f"\nColumn: {column_name}")
    print(f"Original dtype: {original.dtype}")
    print(f"Converted dtype: {converted.dtype}")

    for metric, value in report.items():
        label = metric.replace("_", " ").capitalize()
        print(f"  {label:<28}: {value:,}")

    if report["failed_conversions"] > 0:
        print("  Sample unsuccessful conversions:")
        print(original.loc[failed_mask].head(5).to_string())

    return report


# ============================================================
# TASK 3: SAFE INTEGER CONVERSION
# ============================================================

def parse_item_sequence(value):
    """Convert an exact whole number to a signed Int64 value."""

    if pd.isna(value):
        return pd.NA

    try:
        number = Decimal(str(value))

        if not number.is_finite():
            return pd.NA

        if number != number.to_integral_value():
            return pd.NA

        if not INT64_MIN <= number <= INT64_MAX:
            return pd.NA

        return int(number)

    except (InvalidOperation, ValueError):
        return pd.NA


def convert_item_sequences(series: pd.Series) -> pd.Series:
    """Convert item sequences without truncating fractions."""

    converted_values = [
        parse_item_sequence(value)
        for value in series
    ]

    return pd.Series(
        pd.array(converted_values, dtype="Int64"),
        index=series.index,
        name=series.name,
    )


# ============================================================
# TASKS 3–6: DATA TYPE CONVERSION
# ============================================================

def convert_data_types(
    raw_df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict]:
    """Convert raw columns and generate conversion reports."""

    print_section("3. DATA TYPE CONVERSION AND AUDITING")

    df = raw_df.copy()

    conversion_reports = {}

    # Convert textual identifiers.
    for column in IDENTIFIER_COLUMNS:

        df[column] = raw_df[column].astype("string")

    # Convert order-item sequences to nullable integers.
    df["order_item_id"] = convert_item_sequences(
        raw_df["order_item_id"]
    )

    # Convert financial columns to nullable floating-point values.
    for column in MONETARY_COLUMNS:

        df[column] = pd.to_numeric(
            raw_df[column],
            errors="coerce",
        ).astype("Float64")

    # Convert shipping deadlines into datetime values.
    df["shipping_limit_date"] = pd.to_datetime(
        raw_df["shipping_limit_date"],
        format=DATETIME_FORMAT,
        errors="coerce",
    )

    # Audit all seven required columns.
    for column in EXPECTED_COLUMNS:

        conversion_reports[column] = audit_conversion(
            original=raw_df[column],
            converted=df[column],
            column_name=column,
        )

    print("\nFinal converted data types:")
    print(df.dtypes)

    return df, conversion_reports


# ============================================================
# TARGET DATA TYPE VALIDATION
# ============================================================

def validate_target_dtypes(df: pd.DataFrame) -> bool:
    """Verify that converted columns have their intended types."""

    print_section("4. TARGET DATA TYPE VALIDATION")

    checks = {}

    for column, expected_dtype in EXPECTED_DTYPES.items():

        actual_dtype = str(df[column].dtype)

        checks[column] = actual_dtype == expected_dtype

        print(
            f"{column:<24}"
            f"{actual_dtype:<15}"
            f"{status(checks[column])}"
        )

    checks["shipping_limit_date"] = (
        pd.api.types.is_datetime64_any_dtype(
            df["shipping_limit_date"]
        )
    )

    print(
        f"{'shipping_limit_date':<24}"
        f"{str(df['shipping_limit_date'].dtype):<15}"
        f"{status(checks['shipping_limit_date'])}"
    )

    return all(checks.values())


# ============================================================
# TASK 7: BUSINESS RULE VALIDATION
# ============================================================

def validate_business_rules(
    df: pd.DataFrame,
) -> tuple[dict, dict]:
    """Identify invalid and potentially unusual business values."""

    print_section("5. BUSINESS RULE VALIDATION")

    issues = {}
    warnings = {}

    # Validate textual identifiers.
    for column in IDENTIFIER_COLUMNS:

        series = df[column]

        missing_mask = series.isna()

        blank_mask = (
            series.str.strip().eq("").fillna(False)
        )

        issues[f"missing_{column}"] = int(
            missing_mask.sum()
        )

        issues[f"blank_{column}"] = int(
            blank_mask.sum()
        )

    # Validate order-item sequences.
    item_ids = df["order_item_id"]

    issues["missing_order_item_id"] = int(
        item_ids.isna().sum()
    )

    issues["nonpositive_order_item_id"] = int(
        (item_ids <= 0).fillna(False).sum()
    )

    # Validate monetary values.
    for column in MONETARY_COLUMNS:

        values = df[column]

        finite_mask = np.isfinite(values).fillna(False)

        missing_mask = values.isna()

        nonfinite_mask = (
            values.notna()
            & ~finite_mask
        )

        negative_mask = (
            finite_mask
            & (values < 0)
        ).fillna(False)

        issues[f"missing_{column}"] = int(
            missing_mask.sum()
        )

        issues[f"nonfinite_{column}"] = int(
            nonfinite_mask.sum()
        )

        issues[f"negative_{column}"] = int(
            negative_mask.sum()
        )

    # Missing or unparseable shipping deadlines.
    issues["missing_shipping_limit_date"] = int(
        df["shipping_limit_date"].isna().sum()
    )

    # Zero prices warrant investigation but are not
    # automatically invalid under our nonnegative-price rule.
    warnings["zero_merchandise_prices"] = int(
        (df["price"] == 0).fillna(False).sum()
    )

    print("Business rule violations:")

    for issue, count in issues.items():

        label = issue.replace("_", " ").capitalize()

        print(f"{label:<40}: {count:,}")

    print("\nObservations requiring review:")

    for warning, count in warnings.items():

        label = warning.replace("_", " ").capitalize()

        print(f"{label:<40}: {count:,}")

    return issues, warnings


# ============================================================
# TASK 5: DATETIME ANALYSIS
# ============================================================

def analyze_shipping_dates(df: pd.DataFrame) -> None:
    """Report the observed range of valid shipping deadlines."""

    print_section("6. SHIPPING DEADLINE ANALYSIS")

    dates = df["shipping_limit_date"]

    print(f"Earliest shipping deadline: {dates.min()}")
    print(f"Latest shipping deadline: {dates.max()}")
    print(f"Valid timestamps: {dates.count():,}")
    print(f"Missing timestamps: {dates.isna().sum():,}")

    print(
        "\nNote: Shipping deadlines are not purchase dates "
        "or actual shipment dates."
    )


# ============================================================
# TASK 8: MEMORY OPTIMIZATION
# ============================================================

def analyze_memory_usage(
    raw_df: pd.DataFrame,
    df: pd.DataFrame,
) -> None:
    """Compare memory usage across alternative data types."""

    print_section("7. MEMORY OPTIMIZATION ANALYSIS")

    raw_memory = raw_df.memory_usage(deep=True).sum()
    converted_memory = df.memory_usage(deep=True).sum()

    print(
        f"Text-preserving DataFrame: "
        f"{raw_memory / BYTES_PER_MIB:.2f} MiB"
    )

    print(
        f"Converted DataFrame: "
        f"{converted_memory / BYTES_PER_MIB:.2f} MiB"
    )

    print("\nCategorical conversion experiments:")

    print(
        f"{'Column':<15}"
        f"{'Unique':>12}"
        f"{'Before MiB':>15}"
        f"{'After MiB':>15}"
        f"{'Reduction':>12}"
    )

    print("-" * 69)

    for column in ["seller_id", "product_id", "order_id"]:

        original = df[column]

        categorized = original.astype("category")

        unique_count = original.nunique()

        before_bytes = original.memory_usage(
            index=False,
            deep=True,
        )

        after_bytes = categorized.memory_usage(
            index=False,
            deep=True,
        )

        if before_bytes > 0:

            reduction_pct = (
                (before_bytes - after_bytes)
                / before_bytes
                * 100
            )

            reduction_display = f"{reduction_pct:.2f}%"

        else:
            reduction_display = "N/A"

        print(
            f"{column:<15}"
            f"{unique_count:>12,}"
            f"{before_bytes / BYTES_PER_MIB:>15.4f}"
            f"{after_bytes / BYTES_PER_MIB:>15.4f}"
            f"{reduction_display:>12}"
        )

    print(
        "\nCategorical conversions were experimental. "
        "The analytical DataFrame remains unchanged."
    )


# ============================================================
# TASK 9: FINANCIAL RECONCILIATION
# ============================================================

def calculate_recorded_total(
    series: pd.Series,
) -> float | None:
    """Calculate a total only when the entire column is numeric."""

    if series.empty:
        return None

    if not pd.api.types.is_numeric_dtype(series):
        return None

    if series.isna().any():
        return None

    if not np.isfinite(series).all():
        return None

    total = float(series.sum())

    if not np.isfinite(total):
        return None

    return total


def format_currency(value: float | None) -> str:
    """Format a monetary result or indicate unavailable data."""

    if value is None:
        return "Unavailable"

    return f"R${value:,.2f}"


def reconcile_financial_totals(
    inferred_df: pd.DataFrame,
    raw_df: pd.DataFrame,
    df: pd.DataFrame,
) -> dict:
    """Reconcile financial values and record counts."""

    print_section("8. FINANCIAL RECONCILIATION")

    merchandise_total = calculate_recorded_total(
        df["price"]
    )

    freight_total = calculate_recorded_total(
        df["freight_value"]
    )

    original_merchandise = calculate_recorded_total(
        inferred_df["price"]
    )

    original_freight = calculate_recorded_total(
        inferred_df["freight_value"]
    )

    if merchandise_total is not None and freight_total is not None:

        combined_total = merchandise_total + freight_total

    else:
        combined_total = None

    # Verify the record population.
    records_preserved = (
        len(inferred_df) == len(raw_df) == len(df)
        and raw_df.index.equals(df.index)
    )

    expected_record_count = len(df) == EXPECTED_ROWS

    # Compare converted totals against independently established
    # historical reference figures.
    merchandise_reconciled = (
        merchandise_total is not None
        and isclose(
            merchandise_total,
            REFERENCE_MERCHANDISE_VALUE,
            rel_tol=0,
            abs_tol=FINANCIAL_TOLERANCE,
        )
    )

    freight_reconciled = (
        freight_total is not None
        and isclose(
            freight_total,
            REFERENCE_FREIGHT_VALUE,
            rel_tol=0,
            abs_tol=FINANCIAL_TOLERANCE,
        )
    )

    combined_reconciled = (
        combined_total is not None
        and isclose(
            combined_total,
            REFERENCE_COMBINED_VALUE,
            rel_tol=0,
            abs_tol=FINANCIAL_TOLERANCE,
        )
    )

    # Compare original inferred totals with converted totals.
    original_merchandise_preserved = (
        original_merchandise is not None
        and merchandise_total is not None
        and isclose(
            original_merchandise,
            merchandise_total,
            rel_tol=0,
            abs_tol=FINANCIAL_TOLERANCE,
        )
    )

    original_freight_preserved = (
        original_freight is not None
        and freight_total is not None
        and isclose(
            original_freight,
            freight_total,
            rel_tol=0,
            abs_tol=FINANCIAL_TOLERANCE,
        )
    )

    print(f"Original records: {len(raw_df):,}")
    print(f"Converted records: {len(df):,}")
    print(f"Expected records: {EXPECTED_ROWS:,}")

    print("\nCalculated financial totals:")

    print(
        f"Merchandise value: "
        f"{format_currency(merchandise_total)}"
    )

    print(
        f"Freight charges: "
        f"{format_currency(freight_total)}"
    )

    print(
        f"Combined value: "
        f"{format_currency(combined_total)}"
    )

    print("\nHistorical reference totals:")

    print(
        f"Merchandise value: "
        f"{format_currency(REFERENCE_MERCHANDISE_VALUE)}"
    )

    print(
        f"Freight charges: "
        f"{format_currency(REFERENCE_FREIGHT_VALUE)}"
    )

    print(
        f"Combined value: "
        f"{format_currency(REFERENCE_COMBINED_VALUE)}"
    )

    if merchandise_total is None or freight_total is None:

        print(
            "\nWARNING: Complete financial totals cannot "
            "be calculated because monetary observations "
            "are missing, nonnumeric, or nonfinite."
        )

    reconciliation = {
        "records_preserved": records_preserved,
        "expected_record_count": expected_record_count,
        "merchandise_reconciled": merchandise_reconciled,
        "freight_reconciled": freight_reconciled,
        "combined_reconciled": combined_reconciled,
        "original_merchandise_preserved":
            original_merchandise_preserved,
        "original_freight_preserved":
            original_freight_preserved,
    }

    print("\nReconciliation results:")

    for check, passed in reconciliation.items():

        label = check.replace("_", " ").capitalize()

        print(f"{label:<40}: {status(passed)}")

    return reconciliation


# ============================================================
# TASK 10: FINAL DATA QUALITY SUMMARY
# ============================================================

def print_quality_summary(
    df: pd.DataFrame,
    dtype_valid: bool,
    conversion_reports: dict,
    business_issues: dict,
    business_warnings: dict,
    reconciliation: dict,
) -> None:
    """Summarize the results of all validation stages."""

    print_section("9. FINAL DATA QUALITY SUMMARY")

    conversion_failures = sum(
        report["failed_conversions"]
        for report in conversion_reports.values()
    )

    total_business_issues = sum(
        business_issues.values()
    )

    total_warnings = sum(
        business_warnings.values()
    )

    schema_exact = (
        set(df.columns) == set(EXPECTED_COLUMNS)
    )

    financial_validation = all(
        reconciliation.values()
    )

    quality_checks = {
        "Required column validation": True,
        "Exact column schema": schema_exact,
        "Target data type validation": dtype_valid,
        "Conversion validation": conversion_failures == 0,
        "Business rule validation": total_business_issues == 0,
        "Financial reconciliation": financial_validation,
    }

    for check, passed in quality_checks.items():

        print(f"{check:<36}: {status(passed)}")

    print(
        f"\nTotal conversion failures: "
        f"{conversion_failures:,}"
    )

    print(
        f"Total business rule violations: "
        f"{total_business_issues:,}"
    )

    print(f"Total review warnings: {total_warnings:,}")

    print(
        "\nIssue totals count individual rule violations "
        "and may include multiple issues for the same record."
    )

    overall_pass = all(quality_checks.values())

    if overall_pass and total_warnings == 0:

        print("\nOVERALL STATUS: PASS")

    elif overall_pass:

        print("\nOVERALL STATUS: PASS WITH REVIEW WARNINGS")

    else:

        print("\nOVERALL STATUS: REVIEW REQUIRED")

    print(
        "\nThese results cover the checks implemented "
        "in Lesson 3.4, not complete dataset certification."
    )

    print("No source records have been deleted or imputed.")

    print("=" * 65)


# ============================================================
# MAIN PROGRAM
# ============================================================

def main() -> None:
    """Execute the complete data type analysis workflow."""

    print("=" * 65)
    print("OLIST ORDER ITEMS - DATA TYPE ANALYSIS")
    print("=" * 65)

    # Load using automatic type inference.
    inferred_df = pd.read_csv(FILE_PATH)

    # Load again while preserving textual representations.
    raw_df = pd.read_csv(
        FILE_PATH,
        dtype="string",
        keep_default_na=False,
        na_values=[""],
    )

    # Inspect and validate the source structure.
    inspect_dataset(inferred_df)
    validate_schema(raw_df)

    # Convert data types and audit conversions.
    df, conversion_reports = convert_data_types(raw_df)

    # Verify the resulting column types.
    dtype_valid = validate_target_dtypes(df)

    # Investigate business rule violations.
    business_issues, business_warnings = (
        validate_business_rules(df)
    )

    # Analyze shipping deadlines.
    analyze_shipping_dates(df)

    # Compare memory consumption.
    analyze_memory_usage(raw_df, df)

    # Verify preservation of financial information.
    reconciliation = reconcile_financial_totals(
        inferred_df,
        raw_df,
        df,
    )

    # Produce the final validation report.
    print_quality_summary(
        df=df,
        dtype_valid=dtype_valid,
        conversion_reports=conversion_reports,
        business_issues=business_issues,
        business_warnings=business_warnings,
        reconciliation=reconciliation,
    )


# ============================================================
# PROGRAM ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()
