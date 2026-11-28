
"""Integrate, audit, and analyze related Olist datasets."""

import argparse

from decimal import Decimal, InvalidOperation
from math import isclose

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

DATASET_FILES = {
    "order_items": "olist_order_items_dataset.csv",
    "orders": "olist_orders_dataset.csv",
    "customers": "olist_customers_dataset.csv",
    "products": "olist_products_dataset.csv",
    "sellers": "olist_sellers_dataset.csv",
    "payments": "olist_order_payments_dataset.csv",
    "reviews": "olist_order_reviews_dataset.csv",
    "translations": "product_category_name_translation.csv",
}

REFERENCE_KEYS = {
    "orders": ["order_id"],
    "customers": ["customer_id"],
    "products": ["product_id"],
    "sellers": ["seller_id"],
    "translations": ["product_category_name"],
}

REFERENCE_REQUIRED = {
    "orders": [
        "order_id", "customer_id", "order_status",
    ],
    "customers": [
        "customer_id", "customer_unique_id", "customer_state",
    ],
    "products": [
        "product_id", "product_category_name",
    ],
    "sellers": [
        "seller_id", "seller_state",
    ],
    "translations": [
        "product_category_name",
        "product_category_name_english",
    ],
}

REFERENCE_ATTRIBUTES = {
    "orders": [
        "order_id",
        "customer_id",
        "order_status",
        "order_purchase_timestamp",
        "order_approved_at",
        "order_delivered_carrier_date",
        "order_delivered_customer_date",
        "order_estimated_delivery_date",
    ],
    "customers": [
        "customer_id",
        "customer_unique_id",
        "customer_zip_code_prefix",
        "customer_city",
        "customer_state",
    ],
    "products": [
        "product_id",
        "product_category_name",
        "product_name_lenght",
        "product_description_lenght",
        "product_photos_qty",
        "product_weight_g",
        "product_length_cm",
        "product_height_cm",
        "product_width_cm",
    ],
    "sellers": [
        "seller_id",
        "seller_zip_code_prefix",
        "seller_city",
        "seller_state",
    ],
    "translations": [
        "product_category_name",
        "product_category_name_english",
    ],
}

ITEM_KEY_COLUMNS = [
    "order_id",
    "order_item_id",
]

ITEM_MONEY_COLUMNS = [
    "price",
    "freight_value",
]

PAYMENT_KEY_COLUMNS = [
    "order_id",
    "payment_sequential",
]

FINANCIAL_TOLERANCE = 0.01
PERCENTAGE_TOLERANCE = 1e-6
VALID_REVIEW_SCORES = [1, 2, 3, 4, 5]

UNKNOWN_CATEGORY = "Unknown category"
UNKNOWN_STATE = "Unknown state"

TOP_N = 10


# ============================================================
# GENERAL UTILITIES
# ============================================================

def print_section(title: str) -> None:
    print("\n" + "=" * 75)
    print(title)
    print("=" * 75)


def require_columns(
    df: pd.DataFrame,
    columns: list[str],
    label: str,
) -> None:
    """Require unique column labels and the necessary columns."""

    if not df.columns.is_unique:
        raise ValueError(f"{label}: duplicate column labels.")

    missing = set(columns) - set(df.columns)

    if missing:
        raise ValueError(
            f"{label}: missing columns {sorted(missing)}"
        )


def as_text(values: pd.Series) -> pd.Series:
    """Represent text consistently and treat blank text as missing."""

    result = values.astype("string")

    blank = result.str.strip().eq("").fillna(False)

    return result.mask(blank)


def missing_key_mask(
    df: pd.DataFrame,
    keys: list[str],
) -> pd.Series:
    """Identify records with incomplete business keys."""

    require_columns(df, keys, "Business key")

    masks = [
        as_text(df[column]).isna()
        for column in keys
    ]

    return pd.concat(masks, axis=1).any(axis=1)


def observed_sum(values: pd.Series):
    """Return an observed subtotal, preserving all-missing results."""

    return values.sum(min_count=1)


def safe_percentage(numerator, denominator):
    """Calculate a percentage with denominator protection."""

    if (
        pd.isna(numerator)
        or pd.isna(denominator)
        or denominator <= 0
    ):
        return None

    return float(numerator / denominator * 100)


def financial_match(actual, expected) -> bool:
    """Compare available amounts and preserve missingness semantics."""

    if pd.isna(actual) or pd.isna(expected):
        return bool(
            pd.isna(actual) and pd.isna(expected)
        )

    return isclose(
        float(actual),
        float(expected),
        rel_tol=0,
        abs_tol=FINANCIAL_TOLERANCE,
    )


def format_currency(value) -> str:
    if pd.isna(value):
        return "N/A"

    return f"R${value:,.2f}"


def format_percentage(value) -> str:
    if pd.isna(value):
        return "N/A"

    return f"{value:.2f}%"


def print_table(
    df: pd.DataFrame,
    limit: int | None = None,
) -> None:

    displayed = df if limit is None else df.head(limit)

    print(
        displayed.round(2).to_string(index=False)
    )


# ============================================================
# TASK 1: DATASET INGESTION AND PREPARATION
# ============================================================

def load_all_datasets() -> dict[str, pd.DataFrame]:
    """Load the eight source datasets using Lesson 3.5."""

    # Import here so controlled tests do not need raw CSV files.
    from data_quality_analyzer import load_dataset

    return {
        name: load_dataset(filename)
        for name, filename in DATASET_FILES.items()
    }


def prepare_order_items(
    raw_items: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run the preceding cleaning and reconciliation workflow."""

    from data_quality_analyzer import (
        clean_order_items,
        reconcile_cleaning,
    )

    from seller_performance_analyzer import (
        validate_analytical_input,
    )

    clean, redundant, quarantined = clean_order_items(
        raw_items
    )

    reconciliation = reconcile_cleaning(
        raw_items,
        clean,
        redundant,
        quarantined,
    )

    if not reconciliation["all_passed"]:
        raise ValueError(
            "Lesson 3.5 source reconciliation failed."
        )

    validate_analytical_input(clean)

    validate_item_population(clean)

    return clean, redundant, quarantined


def validate_item_population(df: pd.DataFrame) -> None:
    """Validate the minimum grain and monetary requirements."""

    required = [
        "source_row_id",
        "order_id",
        "order_item_id",
        "product_id",
        "seller_id",
        "price",
        "freight_value",
    ]

    require_columns(df, required, "Clean order items")

    if df.empty:
        raise ValueError("No eligible order items.")

    validate_lookup_key(df, ["source_row_id"])
    validate_lookup_key(df, ITEM_KEY_COLUMNS)

    for column in ["product_id", "seller_id"]:

        if as_text(df[column]).isna().any():
            raise ValueError(f"Invalid item key: {column}")

    for column in ITEM_MONEY_COLUMNS:

        values = df[column]

        if (
            not pd.api.types.is_numeric_dtype(values)
            or pd.api.types.is_bool_dtype(values)
            or pd.api.types.is_complex_dtype(values)
        ):
            raise TypeError(f"{column} must be real numeric data.")

        finite = np.isfinite(
            values.to_numpy(
                dtype=float,
                na_value=np.nan,
            )
        )

        if not finite.all() or (values < 0).any():
            raise ValueError(
                f"Invalid item monetary values: {column}"
            )


# ============================================================
# TASK 2: REFERENCE VALIDATION
# ============================================================

def validate_lookup_key(
    df: pd.DataFrame,
    keys: list[str],
) -> None:
    """Require complete and unique lookup-key combinations."""

    if not keys or len(set(keys)) != len(keys):
        raise ValueError("Invalid key configuration.")

    require_columns(df, keys, "Lookup table")

    if missing_key_mask(df, keys).any():
        raise ValueError(
            f"Missing or blank lookup keys: {keys}"
        )

    if df.duplicated(subset=keys).any():
        raise ValueError(
            f"Non-unique lookup keys: {keys}"
        )


def validate_reference_tables(
    datasets: dict[str, pd.DataFrame],
) -> tuple[dict, pd.DataFrame, dict]:
    """Prepare unique lookup tables and preserve redundant records."""

    references = {}
    audits = []
    redundant_records = {}

    for name, keys in REFERENCE_KEYS.items():

        raw = datasets[name]

        require_columns(
            raw,
            REFERENCE_REQUIRED[name],
            name,
        )

        original = raw.copy()

        missing_mask = original[keys].isna().any(axis=1)

        blank_mask = pd.concat(
            [
                original[key]
                .astype("string")
                .str.strip()
                .eq("")
                .fillna(False)
                for key in keys
            ],
            axis=1,
        ).any(axis=1)

        # Exact duplicates are evaluated before selecting
        # a reduced set of lookup attributes.
        duplicate_mask = original.duplicated(
            keep="first"
        )

        redundant_records[name] = original.loc[
            duplicate_mask
        ].copy()

        lookup = original.loc[
            ~duplicate_mask
        ].copy()

        text_columns = [
            "order_id",
            "customer_id",
            "customer_unique_id",
            "product_id",
            "seller_id",
            "product_category_name",
            "product_category_name_english",
            "customer_state",
            "seller_state",
            "order_status",
        ]

        for column in text_columns:

            if column in lookup.columns:
                lookup[column] = as_text(
                    lookup[column]
                )

        conflict_mask = lookup.duplicated(
            subset=keys,
            keep=False,
        )

        conflict_groups = len(
            lookup.loc[conflict_mask, keys]
            .drop_duplicates()
        )

        audit = {
            "dataset": name,
            "original_rows": len(original),
            "exact_redundant_rows": int(
                duplicate_mask.sum()
            ),
            "missing_key_rows": int(
                missing_mask.sum()
            ),
            "blank_key_rows": int(
                blank_mask.sum()
            ),
            "conflicting_key_groups": conflict_groups,
            "prepared_rows": len(lookup),
        }

        audit["key_valid"] = not (
            missing_key_mask(lookup, keys).any()
            or conflict_mask.any()
        )

        audits.append(audit)

        if not audit["key_valid"]:
            raise ValueError(
                f"Reference validation failed: {audit}"
            )

        validate_lookup_key(lookup, keys)

        # Select only relevant attributes after key validation.
        available_columns = [
            column
            for column in REFERENCE_ATTRIBUTES[name]
            if column in lookup.columns
        ]

        references[name] = lookup[
            available_columns
        ].copy()

    return (
        references,
        pd.DataFrame(audits),
        redundant_records,
    )


def audit_foreign_keys(
    left: pd.DataFrame,
    right: pd.DataFrame,
    key: str,
    label: str,
) -> dict:
    """Distinguish missing, unmatched and matched references."""

    validate_lookup_key(right, [key])

    require_columns(left, [key], label)

    left_keys = as_text(left[key])
    right_keys = as_text(right[key])

    missing = left_keys.isna()

    matched = (
        ~missing
        & left_keys.isin(right_keys)
    )

    unmatched = ~missing & ~matched

    distinct_keys = left_keys.dropna().nunique()

    distinct_matched = left_keys.loc[
        matched
    ].nunique()

    return {
        "relationship": label,
        "left_rows": len(left),
        "missing_key_rows": int(missing.sum()),
        "unmatched_nonmissing_rows": int(
            unmatched.sum()
        ),
        "matched_rows": int(matched.sum()),
        "record_match_pct": safe_percentage(
            matched.sum(),
            len(left),
        ),
        "distinct_nonmissing_keys": int(
            distinct_keys
        ),
        "distinct_matched_keys": int(
            distinct_matched
        ),
        "distinct_key_match_pct": safe_percentage(
            distinct_matched,
            distinct_keys,
        ),
    }


def build_relationship_audit(
    clean_items: pd.DataFrame,
    datasets: dict,
    references: dict,
) -> pd.DataFrame:

    configurations = [
        (
            clean_items,
            references["orders"],
            "order_id",
            "Items -> Orders",
        ),
        (
            clean_items,
            references["products"],
            "product_id",
            "Items -> Products",
        ),
        (
            clean_items,
            references["sellers"],
            "seller_id",
            "Items -> Sellers",
        ),
        (
            references["orders"],
            references["customers"],
            "customer_id",
            "Orders -> Customers",
        ),
        (
            references["products"],
            references["translations"],
            "product_category_name",
            "Products -> Translations",
        ),
        (
            datasets["payments"],
            references["orders"],
            "order_id",
            "Payments -> Orders",
        ),
        (
            datasets["reviews"],
            references["orders"],
            "order_id",
            "Reviews -> Orders",
        ),
    ]

    return pd.DataFrame([
        audit_foreign_keys(left, right, key, name)
        for left, right, key, name in configurations
    ])


# ============================================================
# TASK 3: REUSABLE AUDITED LEFT JOIN
# ============================================================

def assert_source_preserved(
    before: pd.DataFrame,
    after: pd.DataFrame,
    identity_columns: list[str],
) -> None:
    """Verify all original values using their business identities."""

    validate_lookup_key(before, identity_columns)
    validate_lookup_key(after, identity_columns)

    if len(before) != len(after):
        raise ValueError("Source row count changed.")

    before_aligned = (
        before.set_index(identity_columns)
        .sort_index()
    )

    after_aligned = (
        after[before.columns]
        .set_index(identity_columns)
        .sort_index()
    )

    try:

        pd.testing.assert_frame_equal(
            before_aligned,
            after_aligned,
            check_dtype=False,
            check_exact=True,
        )

    except AssertionError as error:

        raise ValueError(
            "Original record identities or values changed."
        ) from error


def audited_left_join(
    left: pd.DataFrame,
    right: pd.DataFrame,
    *,
    keys: list[str],
    name: str,
    cardinality: str,
    identity_columns: list[str],
    additive_columns: list[str],
) -> tuple[pd.DataFrame, dict]:
    """Perform a grain-preserving and financially audited join."""

    if cardinality not in {
        "one_to_one",
        "many_to_one",
    }:
        raise ValueError(
            "Only grain-preserving left joins are supported."
        )

    require_columns(
        left,
        keys + identity_columns + additive_columns,
        name,
    )

    validate_lookup_key(right, keys)
    validate_lookup_key(left, identity_columns)

    overlapping_columns = (
        set(left.columns)
        & set(right.columns)
    ) - set(keys)

    if overlapping_columns:
        raise ValueError(
            f"{name}: unexpected overlapping columns "
            f"{sorted(overlapping_columns)}"
        )

    indicator_name = f"{name}_match"

    if (
        indicator_name in left.columns
        or indicator_name in right.columns
    ):
        raise ValueError("Merge indicator name already exists.")

    # Textual join keys are standardized upstream.
    # Incompatible key types must not be silently coerced here.
    for key in keys:

        left_values = left[key].dropna()
        right_values = right[key].dropna()

        
    # Textual join keys are standardized upstream.
    # Python's built-in all() safely handles empty Series.
    for key in keys:

        left_values = left[key].dropna()
        right_values = right[key].dropna()

        left_text = all(
            isinstance(value, str)
            for value in left_values
        )

        right_text = all(
            isinstance(value, str)
            for value in right_values
        )

        same_dtype = pd.api.types.is_dtype_equal(
            left[key].dtype,
            right[key].dtype,
        )

        if not (
            same_dtype or (left_text and right_text)
        ):
            raise TypeError(
                f"{name}: incompatible join key types: {key}"
            )
  
        same_dtype = pd.api.types.is_dtype_equal(
            left[key].dtype,
            right[key].dtype,
        )

        if not (
            same_dtype or (left_text and right_text)
        ):
            raise TypeError(
                f"{name}: incompatible join key types: {key}"
            )

    result = left.merge(
        right,
        on=keys,
        how="left",
        validate=cardinality,
        indicator=indicator_name,
        sort=False,
    )

    assert_source_preserved(
        left,
        result,
        identity_columns,
    )

    matched = result[indicator_name].eq("both")
    unmatched = result[indicator_name].eq("left_only")

    missing = missing_key_mask(result, keys)

    if (matched & missing).any():
        raise ValueError(
            f"{name}: missing keys unexpectedly matched."
        )

    known_key_rows = result.loc[
        ~missing, keys
    ]

    matched_key_rows = result.loc[
        matched & ~missing, keys
    ]

    distinct_keys = len(
        known_key_rows.drop_duplicates()
    )

    distinct_matched = len(
        matched_key_rows.drop_duplicates()
    )

    audit = {
        "join_name": name,
        "cardinality": cardinality,
        "input_rows": len(left),
        "output_rows": len(result),
        "matched_rows": int(matched.sum()),
        "unmatched_rows": int(unmatched.sum()),
        "missing_key_rows": int(missing.sum()),
        "unmatched_nonmissing_rows": int(
            (unmatched & ~missing).sum()
        ),
        "record_match_pct": safe_percentage(
            matched.sum(),
            len(result),
        ),
        "distinct_key_match_pct": safe_percentage(
            distinct_matched,
            distinct_keys,
        ),
        "source_preserved": True,
    }

    for column in additive_columns:

        before_total = observed_sum(left[column])

        after_total = observed_sum(result[column])

        if not financial_match(
            after_total,
            before_total,
        ):
            raise ValueError(
                f"{name}: financial reconciliation failed "
                f"for {column}"
            )

        matched_total = observed_sum(
            result.loc[matched, column]
        )

        unmatched_total = observed_sum(
            result.loc[unmatched, column]
        )

        audit[f"{column}_before"] = before_total
        audit[f"{column}_after"] = after_total

        audit[f"{column}_matched"] = (
            matched_total if matched.any() else 0.0
        )

        audit[f"{column}_unmatched"] = (
            unmatched_total if unmatched.any() else 0.0
        )

        audit[f"{column}_missing_values"] = int(
            result[column].isna().sum()
        )

        audit[f"{column}_match_pct"] = safe_percentage(
            audit[f"{column}_matched"],
            before_total,
        )

    return result, audit


# ============================================================
# TASK 4: ITEM-LEVEL INTEGRATION
# ============================================================

def add_reporting_category(
    df: pd.DataFrame,
) -> pd.DataFrame:

    result = df.copy()

    portuguese = as_text(
        result["product_category_name"]
    )

    english = as_text(
        result["product_category_name_english"]
    )

    result["reporting_category"] = (
        english.combine_first(
            portuguese
        )
        .fillna(UNKNOWN_CATEGORY)
    )

    translation_status = pd.Series(
        "unknown",
        index=result.index,
        dtype="string",
    )

    translation_status.loc[
        portuguese.notna()
    ] = "portuguese_fallback"

    translation_status.loc[
        english.notna()
    ] = "translated"

    result["category_translation_status"] = (
        translation_status
    )

    return result


def build_integrated_items(
    clean_items: pd.DataFrame,
    references: dict,
) -> tuple[pd.DataFrame, pd.DataFrame]:

    validate_item_population(clean_items)

    result = clean_items.copy()

    audits = []

    stages = [
        ("orders", "order_id", "item_order"),
        ("customers", "customer_id", "item_customer"),
        ("products", "product_id", "item_product"),
        (
            "translations",
            "product_category_name",
            "item_translation",
        ),
        ("sellers", "seller_id", "item_seller"),
    ]

    for table_name, key, label in stages:

        result, audit = audited_left_join(
            result,
            references[table_name],
            keys=[key],
            name=label,
            cardinality="many_to_one",
            identity_columns=["source_row_id"],
            additive_columns=ITEM_MONEY_COLUMNS,
        )

        audits.append(audit)

    result = add_reporting_category(result)

    validate_lookup_key(
        result,
        ITEM_KEY_COLUMNS,
    )

    return result, pd.DataFrame(audits)

# ============================================================
# EVENT PREPARATION UTILITIES
# ============================================================

def prepare_event_rows(
    raw: pd.DataFrame,
    required_columns: list[str],
    label: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Separate exact redundant event observations."""

    require_columns(raw, required_columns, label)

    if "source_row_id" in raw.columns:
        raise ValueError(
            f"{label}: source_row_id is reserved."
        )

    original = raw.reset_index(drop=True).copy()

    duplicate_mask = original.duplicated(
        keep="first"
    )

    original.insert(
        0,
        "source_row_id",
        np.arange(len(original)),
    )

    redundant = original.loc[
        duplicate_mask
    ].copy()

    observations = original.loc[
        ~duplicate_mask
    ].copy()

    observations["order_id"] = as_text(
        observations["order_id"]
    )

    return observations, redundant


def parse_positive_integer(value):
    """Parse an exact positive integer within signed Int64 range."""

    if pd.isna(value):
        return pd.NA

    try:

        number = Decimal(str(value))

    except (InvalidOperation, ValueError):

        return pd.NA

    if (
        not number.is_finite()
        or number <= 0
        or number > 2**63 - 1
        or number != number.to_integral_value()
    ):
        return pd.NA

    return int(number)


def parse_nonnegative_amounts(
    values: pd.Series,
) -> pd.Series:
    """Convert usable financial amounts without replacing errors by zero."""

    converted = pd.to_numeric(
        values,
        errors="coerce",
    ).astype("Float64")

    finite = np.isfinite(converted).fillna(False)

    valid = (
        converted.notna()
        & finite
        & converted.ge(0).fillna(False)
    )

    return converted.where(valid)


# ============================================================
# TASK 5: PAYMENT AGGREGATION
# ============================================================

def aggregate_payments(
    payments: pd.DataFrame,
) -> dict:
    """Validate payment observations and aggregate to order grain."""

    required = [
        "order_id",
        "payment_sequential",
        "payment_type",
        "payment_value",
    ]

    observations, redundant = prepare_event_rows(
        payments,
        required,
        "Payments",
    )

    observations["parsed_payment_sequence"] = (
        observations["payment_sequential"]
        .map(parse_positive_integer)
        .astype("Int64")
    )

    observations["usable_payment_value"] = (
        parse_nonnegative_amounts(
            observations["payment_value"]
        )
    )

    observations["known_payment_type"] = as_text(
        observations["payment_type"]
    )

    missing_order = observations["order_id"].isna()

    invalid_sequence = (
        observations["parsed_payment_sequence"]
        .isna()
    )

    candidate_mask = (
        ~missing_order & ~invalid_sequence
    )

    conflict_mask = pd.Series(
        False,
        index=observations.index,
    )

    conflict_mask.loc[candidate_mask] = (
        observations.loc[candidate_mask]
        .duplicated(
            subset=[
                "order_id",
                "parsed_payment_sequence",
            ],
            keep=False,
        )
    )

    observations["missing_order_key"] = missing_order

    observations["invalid_payment_sequence"] = (
        invalid_sequence
    )

    observations["conflicting_payment_key"] = (
        conflict_mask
    )

    observations["invalid_payment_amount"] = (
        observations["usable_payment_value"].isna()
    )

    observations["missing_payment_type"] = (
        observations["known_payment_type"].isna()
    )

    if "payment_installments" in observations.columns:

        observations["missing_installment_information"] = (
            as_text(
                observations["payment_installments"]
            ).isna()
        )

    # Structural problems prevent reliable identification
    # of an individual payment observation.
    quarantine_mask = (
        missing_order
        | invalid_sequence
        | conflict_mask
    )

    quarantined = observations.loc[
        quarantine_mask
    ].copy()

    retained = observations.loc[
        ~quarantine_mask
    ].copy()

    # Records with valid keys but invalid amounts remain
    # attributable observations; their unusable values
    # are retained in the original payment_value column.
    invalid_amount_records = retained.loc[
        retained["invalid_payment_amount"]
    ].copy()

    known_observations = observations.loc[
        observations["order_id"].notna()
    ]

    # Include every attributable source order, even when
    # all of its payment observations were quarantined.
    source_counts = (
        known_observations.groupby(
            "order_id",
            as_index=False,
        )
        .agg(
            source_payment_observation_count=(
                "order_id", "size"
            )
        )
    )

    retained_summary = (
        retained.groupby(
            "order_id",
            as_index=False,
        )
        .agg(
            payment_record_count=(
                "parsed_payment_sequence", "size"
            ),
            valid_payment_value_count=(
                "usable_payment_value", "count"
            ),
            recorded_payment_subtotal=(
                "usable_payment_value", observed_sum
            ),
            distinct_payment_types=(
                "known_payment_type", "nunique"
            ),
            missing_payment_type_count=(
                "missing_payment_type", "sum"
            ),
        )
    )

    summary = source_counts.merge(
        retained_summary,
        on="order_id",
        how="left",
        validate="one_to_one",
    )

    count_columns = [
        "payment_record_count",
        "valid_payment_value_count",
        "distinct_payment_types",
        "missing_payment_type_count",
    ]

    for column in count_columns:

        summary[column] = (
            summary[column]
            .fillna(0)
            .astype("Int64")
        )

    summary["quarantined_payment_count"] = (
        summary["source_payment_observation_count"]
        - summary["payment_record_count"]
    )

    summary["invalid_payment_value_count"] = (
        summary["payment_record_count"]
        - summary["valid_payment_value_count"]
    )

    summary["payment_coverage_complete"] = (
        summary["source_payment_observation_count"].gt(0)
        & summary["quarantined_payment_count"].eq(0)
        & summary["invalid_payment_value_count"].eq(0)
    )

    validate_lookup_key(summary, ["order_id"])

    audit = {
        "raw_rows": len(payments),
        "retained_rows": len(retained),
        "redundant_rows": len(redundant),
        "quarantined_rows": len(quarantined),
        "missing_order_key_rows": int(
            missing_order.sum()
        ),
        "conflicting_payment_key_rows": int(
            conflict_mask.sum()
        ),
        "invalid_retained_amount_rows": len(
            invalid_amount_records
        ),
        "missing_payment_type_rows": int(
            observations["missing_payment_type"].sum()
        ),
        "observed_retained_payment_value": observed_sum(
            retained["usable_payment_value"]
        ),
        "observed_quarantined_payment_value": observed_sum(
            quarantined["usable_payment_value"]
        ),
    }

    if "missing_installment_information" in observations:

        audit["missing_installment_information_rows"] = int(
            observations[
                "missing_installment_information"
            ].sum()
        )

    return {
        "summary": summary,
        "retained": retained,
        "redundant": redundant,
        "quarantined": quarantined,
        "invalid_amount_records": invalid_amount_records,
        "audit": audit,
    }


# ============================================================
# TASK 6: REVIEW AGGREGATION
# ============================================================

def aggregate_reviews(
    reviews: pd.DataFrame,
) -> dict:
    """Preserve review observations and aggregate usable scores."""

    required = [
        "review_id",
        "order_id",
        "review_score",
        "review_comment_message",
    ]

    observations, redundant = prepare_event_rows(
        reviews,
        required,
        "Reviews",
    )

    observations["normalized_review_id"] = as_text(
        observations["review_id"]
    )

    scores = pd.to_numeric(
        observations["review_score"],
        errors="coerce",
    ).astype("Float64")

    valid_scores = scores.isin(
        VALID_REVIEW_SCORES
    )

    observations["usable_review_score"] = (
        scores.where(valid_scores)
    )

    observations["invalid_review_score"] = (
        ~valid_scores
    )

    observations["has_written_comment"] = (
        as_text(
            observations["review_comment_message"]
        ).notna()
    )

    known_review_ids = (
        observations["normalized_review_id"].notna()
    )

    observations["review_id_conflict"] = (
        known_review_ids
        & observations.duplicated(
            subset=["normalized_review_id"],
            keep=False,
        )
    )

    observations["missing_review_id"] = (
        ~known_review_ids
    )

    missing_order = observations["order_id"].isna()

    quarantined = observations.loc[
        missing_order
    ].copy()

    retained = observations.loc[
        ~missing_order
    ].copy()

    # Policy: retain nonidentical observations with valid
    # order references, including flagged review-ID conflicts.
    summary = (
        retained.groupby(
            "order_id",
            as_index=False,
        )
        .agg(
            review_observation_count=(
                "order_id", "size"
            ),
            valid_score_count=(
                "usable_review_score", "count"
            ),
            average_review_score=(
                "usable_review_score", "mean"
            ),
            minimum_review_score=(
                "usable_review_score", "min"
            ),
            maximum_review_score=(
                "usable_review_score", "max"
            ),
            written_comment_count=(
                "has_written_comment", "sum"
            ),
            review_id_conflict_count=(
                "review_id_conflict", "sum"
            ),
            missing_review_id_count=(
                "missing_review_id", "sum"
            ),
        )
    )

    summary["invalid_score_count"] = (
        summary["review_observation_count"]
        - summary["valid_score_count"]
    )

    summary["review_identity_issue"] = (
        summary["review_id_conflict_count"].gt(0)
        | summary["missing_review_id_count"].gt(0)
    )

    validate_lookup_key(summary, ["order_id"])

    audit = {
        "raw_rows": len(reviews),
        "retained_rows": len(retained),
        "redundant_rows": len(redundant),
        "quarantined_rows": len(quarantined),
        "missing_order_key_rows": int(
            missing_order.sum()
        ),
        "repeated_review_id_rows": int(
            observations["review_id_conflict"].sum()
        ),
        "repeated_order_id_rows": int(
            retained.duplicated(
                subset=["order_id"],
                keep=False,
            ).sum()
        ),
        "invalid_score_rows": int(
            retained["invalid_review_score"].sum()
        ),
        "missing_review_id_rows": int(
            retained["missing_review_id"].sum()
        ),
    }

    return {
        "summary": summary,
        "retained": retained,
        "redundant": redundant,
        "quarantined": quarantined,
        "audit": audit,
    }


# ============================================================
# TASK 7: ORDER-LEVEL INTEGRATION
# ============================================================

def summarize_item_orders(
    clean_items: pd.DataFrame,
) -> pd.DataFrame:
    """Construct the order-grain summary from eligible items."""

    result = (
        clean_items.groupby(
            "order_id",
            as_index=False,
            dropna=False,
        )
        .agg(
            merchandise_value=("price", "sum"),
            freight_charges=("freight_value", "sum"),
            item_count=("order_item_id", "size"),
            distinct_sellers=("seller_id", "nunique"),
        )
    )

    result["combined_value"] = (
        result["merchandise_value"]
        + result["freight_charges"]
    )

    return result


def count_items_by_order(
    df: pd.DataFrame,
    output_column: str,
) -> pd.DataFrame:
    """Count records with attributable order IDs."""

    if df.empty:

        return pd.DataFrame({
            "order_id": pd.Series(dtype="string"),
            output_column: pd.Series(dtype="Int64"),
        })

    require_columns(df, ["order_id"], output_column)

    keys = as_text(df["order_id"]).dropna()

    return (
        keys.value_counts(sort=False)
        .rename_axis("order_id")
        .reset_index(name=output_column)
    )


def has_unattributed_records(
    df: pd.DataFrame,
) -> bool:

    if df.empty:
        return False

    return bool(
        as_text(df["order_id"]).isna().any()
    )


def build_integrated_orders(
    references: dict,
    clean_items: pd.DataFrame,
    redundant_items: pd.DataFrame,
    quarantined_items: pd.DataFrame,
    payment_summary: pd.DataFrame,
    review_summary: pd.DataFrame,
    *,
    item_aggregator=None,
) -> tuple[pd.DataFrame, pd.DataFrame]:

    result = references["orders"].copy()

    validate_lookup_key(result, ["order_id"])

    audits = []

    # Use one-to-one customer integration only when
    # customer_id is complete and unique on the order side.
    customer_keys = result["customer_id"]

    customer_cardinality = (
        "one_to_one"
        if (
            customer_keys.notna().all()
            and customer_keys.is_unique
        )
        else "many_to_one"
    )

    result, audit = audited_left_join(
        result,
        references["customers"],
        keys=["customer_id"],
        name="order_customer",
        cardinality=customer_cardinality,
        identity_columns=["order_id"],
        additive_columns=[],
    )

    audits.append(audit)

    # Production can inject Lesson 3.6 aggregate_orders().
    # The local equivalent supports independent test fixtures.
    aggregator = (
        item_aggregator or summarize_item_orders
    )

    item_summary = aggregator(clean_items).rename(
        columns={
            "merchandise_value": "item_merchandise_subtotal",
            "freight_charges": "item_freight_subtotal",
            "combined_value": "combined_item_value",
            "item_count": "eligible_item_count",
        }
    )

    redundant_counts = count_items_by_order(
        redundant_items,
        "redundant_item_count",
    )

    quarantined_counts = count_items_by_order(
        quarantined_items,
        "quarantined_item_count",
    )

    stages = [
        ("order_items", item_summary),
        ("order_redundant_items", redundant_counts),
        ("order_quarantined_items", quarantined_counts),
        ("order_payments", payment_summary),
        ("order_reviews", review_summary),
    ]

    possible_additive_columns = [
        "item_merchandise_subtotal",
        "item_freight_subtotal",
        "combined_item_value",
        "recorded_payment_subtotal",
    ]

    for name, lookup in stages:

        existing_additive_columns = [
            column
            for column in possible_additive_columns
            if column in result.columns
        ]

        result, audit = audited_left_join(
            result,
            lookup,
            keys=["order_id"],
            name=name,
            cardinality="one_to_one",
            identity_columns=["order_id"],
            additive_columns=existing_additive_columns,
        )

        audits.append(audit)

    count_columns = [
        "eligible_item_count",
        "distinct_sellers",
        "redundant_item_count",
        "quarantined_item_count",
        "source_payment_observation_count",
        "payment_record_count",
        "valid_payment_value_count",
        "distinct_payment_types",
        "missing_payment_type_count",
        "quarantined_payment_count",
        "invalid_payment_value_count",
        "review_observation_count",
        "valid_score_count",
        "invalid_score_count",
        "written_comment_count",
        "review_id_conflict_count",
        "missing_review_id_count",
    ]

    for column in count_columns:

        result[column] = (
            result[column]
            .fillna(0)
            .astype("Int64")
        )

    result["has_eligible_items"] = (
        result["eligible_item_count"].gt(0)
    )

    result["has_payment_observations"] = (
        result["source_payment_observation_count"].gt(0)
    )

    result["has_review_observations"] = (
        result["review_observation_count"].gt(0)
    )

    result["has_usable_review_score"] = (
        result["valid_score_count"].gt(0)
    )

    result["payment_coverage_complete"] = (
        result["payment_coverage_complete"]
        .astype("boolean")
        .fillna(False)
    )

    result["review_identity_issue"] = (
        result["review_identity_issue"]
        .astype("boolean")
        .fillna(False)
    )

    item_coverage = pd.Series(
        "no_eligible_items",
        index=result.index,
        dtype="string",
    )

    item_coverage.loc[
        result["has_eligible_items"]
    ] = "eligible_items_no_known_quarantine"

    item_coverage.loc[
        result["has_eligible_items"]
        & result["quarantined_item_count"].gt(0)
    ] = "partial_item_coverage"

    item_coverage.loc[
        ~result["has_eligible_items"]
        & result["quarantined_item_count"].gt(0)
    ] = "all_known_items_quarantined"

    result["item_coverage_status"] = item_coverage

    result["item_coverage_suitable"] = (
        result["has_eligible_items"]
        & result["quarantined_item_count"].eq(0)
    )

    # Missing order IDs on quarantined records prevent
    # attribution of those exclusions to specific orders.
    result["unattributed_item_exclusions_exist"] = (
        has_unattributed_records(quarantined_items)
    )

    return result, pd.DataFrame(audits)

# ============================================================
# TASK 8: INTEGRATED BUSINESS ANALYTICS
# ============================================================

def aggregate_commercial_dimension(
    df: pd.DataFrame,
    dimension: str,
    unknown_label: str,
) -> pd.DataFrame:
    """Aggregate merchandise activity by a reporting dimension."""

    result = df.copy()

    result[dimension] = as_text(
        result[dimension]
    ).fillna(unknown_label)

    summary = (
        result.groupby(
            dimension,
            as_index=False,
            dropna=False,
            observed=True,
        )
        .agg(
            merchandise_value=("price", "sum"),
            freight_charges=("freight_value", "sum"),
            item_count=("order_id", "size"),
            distinct_orders=("order_id", "nunique"),
            distinct_products=("product_id", "nunique"),
            distinct_sellers=("seller_id", "nunique"),
            average_item_price=("price", "mean"),
        )
    )

    denominator = summary["merchandise_value"].where(
        summary["merchandise_value"].gt(0)
    )

    summary["freight_to_price_pct"] = (
        summary["freight_charges"]
        / denominator
        * 100
    )

    total = float(result["price"].sum())

    if total > 0:

        summary["merchandise_share_pct"] = (
            summary["merchandise_value"]
            / total
            * 100
        )

    else:

        summary["merchandise_share_pct"] = pd.NA

    return (
        summary.sort_values(
            ["merchandise_value", dimension],
            ascending=[False, True],
        )
        .reset_index(drop=True)
    )


def analyze_categories(
    df: pd.DataFrame,
) -> pd.DataFrame:

    return aggregate_commercial_dimension(
        df,
        "reporting_category",
        UNKNOWN_CATEGORY,
    )


def analyze_customer_geography(
    df: pd.DataFrame,
) -> pd.DataFrame:

    return aggregate_commercial_dimension(
        df,
        "customer_state",
        UNKNOWN_STATE,
    )


def analyze_seller_geography(
    df: pd.DataFrame,
) -> pd.DataFrame:

    return aggregate_commercial_dimension(
        df,
        "seller_state",
        UNKNOWN_STATE,
    )


def analyze_state_relationships(
    df: pd.DataFrame,
) -> pd.DataFrame:

    result = df.copy()

    customer_state = as_text(
        result["customer_state"]
    )

    seller_state = as_text(
        result["seller_state"]
    )

    known = (
        customer_state.notna()
        & seller_state.notna()
    )

    same_state = (
        customer_state.eq(seller_state)
        .fillna(False)
    )

    result["state_relationship"] = pd.Series(
        "Unknown geography",
        index=result.index,
        dtype="string",
    )

    result.loc[
        known & same_state,
        "state_relationship",
    ] = "Same state"

    result.loc[
        known & ~same_state,
        "state_relationship",
    ] = "Different states"

    return aggregate_commercial_dimension(
        result,
        "state_relationship",
        "Unknown geography",
    )


def analyze_order_status(
    items: pd.DataFrame,
    orders: pd.DataFrame,
) -> dict:
    """Report item activity and order counts at separate grains."""

    item_summary = aggregate_commercial_dimension(
        items,
        "order_status",
        "Unknown status",
    )

    order_copy = orders.copy()

    order_copy["order_status"] = as_text(
        order_copy["order_status"]
    ).fillna("Unknown status")

    order_counts = (
        order_copy.groupby(
            "order_status",
            as_index=False,
        )
        .agg(
            order_count=("order_id", "size")
        )
    )

    if len(orders) > 0:

        order_counts["order_share_pct"] = (
            order_counts["order_count"]
            / len(orders)
            * 100
        )

    else:

        order_counts["order_share_pct"] = pd.NA

    delivered_items = items.loc[
        items["order_status"].eq("delivered")
        .fillna(False)
    ]

    return {
        "item_status_summary": item_summary,
        "order_status_summary": order_counts,
        "delivered_merchandise_value": float(
            delivered_items["price"].sum()
        ),
        "delivered_item_count": len(delivered_items),
        "delivered_order_count": int(
            orders["order_status"]
            .eq("delivered")
            .fillna(False)
            .sum()
        ),
    }


def analyze_repeat_customers(
    orders: pd.DataFrame,
    *,
    delivered_only: bool = True,
) -> dict:

    if delivered_only:

        population = orders.loc[
            orders["order_status"].eq("delivered")
            .fillna(False)
        ].copy()

    else:

        population = orders.copy()

    customer_ids = as_text(
        population["customer_unique_id"]
    )

    known = population.loc[
        customer_ids.notna()
    ].copy()

    known["customer_unique_id"] = customer_ids.loc[
        known.index
    ]

    customer_summary = (
        known.groupby(
            "customer_unique_id",
            as_index=False,
        )
        .agg(
            distinct_orders=("order_id", "nunique")
        )
    )

    repeat_customers = customer_summary.loc[
        customer_summary["distinct_orders"].ge(2)
    ]

    return {
        "population": (
            "delivered_orders"
            if delivered_only
            else "all_validated_orders"
        ),
        "orders_in_scope": len(population),
        "orders_with_known_customers": len(known),
        "orders_with_unknown_customers": (
            len(population) - len(known)
        ),
        "distinct_customers": len(customer_summary),
        "repeat_customers": len(repeat_customers),
        "repeat_purchase_pct": safe_percentage(
            len(repeat_customers),
            len(customer_summary),
        ),
        "customer_summary": customer_summary,
    }


def analyze_payment_differences(
    orders: pd.DataFrame,
    *,
    unattributed_payment_exclusions: bool = False,
) -> dict:
    """Compare observed amounts only for suitable order populations."""

    suitable = (
        orders["item_coverage_suitable"]
        & orders["payment_coverage_complete"]
        & orders["recorded_payment_subtotal"].notna()
        & orders["combined_item_value"].notna()
        & ~orders["unattributed_item_exclusions_exist"]
    )

    # Conservative policy: do not classify differences
    # when excluded payments cannot be attributed to orders.
    if unattributed_payment_exclusions:

        suitable = pd.Series(
            False,
            index=orders.index,
        )

    comparable = orders.loc[suitable].copy()

    comparable["payment_difference"] = (
        comparable["recorded_payment_subtotal"]
        - comparable["combined_item_value"]
    )

    comparable["absolute_payment_difference"] = (
        comparable["payment_difference"].abs()
    )

    comparable["difference_above_tolerance"] = (
        comparable["absolute_payment_difference"]
        .gt(FINANCIAL_TOLERANCE)
    )

    different = comparable.loc[
        comparable["difference_above_tolerance"]
    ]

    return {
        "total_orders": len(orders),
        "comparable_orders": len(comparable),
        "noncomparable_orders": (
            len(orders) - len(comparable)
        ),
        "orders_with_material_difference": len(
            different
        ),
        "difference_rate_pct": safe_percentage(
            len(different),
            len(comparable),
        ),
        "net_observed_difference": observed_sum(
            comparable["payment_difference"]
        ),
        "absolute_observed_difference": observed_sum(
            comparable["absolute_payment_difference"]
        ),
        "comparable_table": comparable,
        "difference_table": different.sort_values(
            "absolute_payment_difference",
            ascending=False,
        ),
    }


def analyze_review_performance(
    orders: pd.DataFrame,
) -> dict:

    has_reviews = orders[
        "has_review_observations"
    ]

    has_scores = orders[
        "has_usable_review_score"
    ]

    reviewed_orders = orders.loc[
        has_scores
    ]

    conflict_free = reviewed_orders.loc[
        ~reviewed_orders["review_identity_issue"]
    ]

    valid_count = int(
        orders["valid_score_count"].sum()
    )

    weighted_score_sum = (
        reviewed_orders["average_review_score"]
        * reviewed_orders["valid_score_count"]
    ).sum()

    return {
        "total_orders": len(orders),
        "orders_with_reviews": int(
            has_reviews.sum()
        ),
        "orders_without_reviews": int(
            (~has_reviews).sum()
        ),
        "orders_with_usable_scores": int(
            has_scores.sum()
        ),
        "reviewed_orders_without_usable_scores": int(
            (has_reviews & ~has_scores).sum()
        ),
        "review_observation_count": int(
            orders["review_observation_count"].sum()
        ),
        "valid_score_count": valid_count,
        "invalid_score_count": int(
            orders["invalid_score_count"].sum()
        ),
        "usable_review_coverage_pct": safe_percentage(
            has_scores.sum(),
            len(orders),
        ),
        "order_weighted_average_score": (
            reviewed_orders["average_review_score"].mean()
        ),
        "observation_weighted_average_score": (
            float(weighted_score_sum / valid_count)
            if valid_count > 0
            else None
        ),
        "orders_with_review_identity_issues": int(
            orders["review_identity_issue"].sum()
        ),
        "average_score_excluding_identity_issues": (
            conflict_free["average_review_score"].mean()
        ),
    }


def analyze_attribute_coverage(
    items: pd.DataFrame,
) -> pd.DataFrame:

    masks = {
        "Product reference unmatched": (
            items["item_product_match"].eq("left_only")
        ),
        "Category unavailable": (
            items["category_translation_status"]
            .eq("unknown")
        ),
        "English translation unavailable": (
            as_text(
                items["product_category_name_english"]
            ).isna()
        ),
        "Customer identity unavailable": (
            as_text(
                items["customer_unique_id"]
            ).isna()
        ),
        "Customer geography unavailable": (
            as_text(items["customer_state"]).isna()
        ),
        "Seller geography unavailable": (
            as_text(items["seller_state"]).isna()
        ),
    }

    total_value = float(items["price"].sum())

    records = []

    for name, mask in masks.items():

        affected_value = float(
            items.loc[mask, "price"].sum()
        )

        records.append({
            "coverage_issue": name,
            "affected_items": int(mask.sum()),
            "affected_item_pct": safe_percentage(
                mask.sum(),
                len(items),
            ),
            "affected_merchandise_value": affected_value,
            "affected_merchandise_pct": safe_percentage(
                affected_value,
                total_value,
            ),
        })

    return pd.DataFrame(records)


def build_business_reports(
    items: pd.DataFrame,
    orders: pd.DataFrame,
    payment_result: dict,
) -> dict:

    return {
        "categories": analyze_categories(items),
        "customer_geography": (
            analyze_customer_geography(items)
        ),
        "seller_geography": (
            analyze_seller_geography(items)
        ),
        "state_relationships": (
            analyze_state_relationships(items)
        ),
        "order_status": analyze_order_status(
            items,
            orders,
        ),
        "repeat_customers": analyze_repeat_customers(
            orders,
            delivered_only=True,
        ),
        "all_order_customers": analyze_repeat_customers(
            orders,
            delivered_only=False,
        ),
        "payment_differences": analyze_payment_differences(
            orders,
            unattributed_payment_exclusions=(
                has_unattributed_records(
                    payment_result["quarantined"]
                )
            ),
        ),
        "reviews": analyze_review_performance(orders),
        "attribute_coverage": (
            analyze_attribute_coverage(items)
        ),
    }


# ============================================================
# TASK 9: INTEGRATION RECONCILIATION
# ============================================================

def source_preservation_check(
    before: pd.DataFrame,
    after: pd.DataFrame,
    identities: list[str],
) -> bool:

    try:

        assert_source_preserved(
            before,
            after,
            identities,
        )

    except ValueError:

        return False

    return True


def numeric_columns_match(
    actual: pd.Series,
    expected: pd.Series,
    *,
    tolerance: float = 0,
) -> bool:
    """Compare aligned values, including identical missingness."""

    if len(actual) != len(expected):
        return False

    if not actual.isna().reset_index(drop=True).equals(
        expected.isna().reset_index(drop=True)
    ):
        return False

    return bool(
        np.allclose(
            actual.to_numpy(
                dtype=float,
                na_value=np.nan,
            ),
            expected.to_numpy(
                dtype=float,
                na_value=np.nan,
            ),
            rtol=0,
            atol=tolerance,
            equal_nan=True,
        )
    )


def verify_child_attachment(
    orders: pd.DataFrame,
    child_summary: pd.DataFrame,
    mapping: dict[str, str],
    *,
    count_fields: tuple[str, ...] = (),
    tolerance: float = 0,
) -> bool:
    """Independently verify values attached to each order."""

    validate_lookup_key(
        child_summary,
        ["order_id"],
    )

    lookup = child_summary.set_index("order_id")

    for source_column, target_column in mapping.items():

        expected = orders["order_id"].map(
            lookup[source_column]
        )

        actual = orders[target_column]

        if target_column in count_fields:

            expected = expected.fillna(0)

            field_tolerance = 0

        else:

            field_tolerance = tolerance

        if not numeric_columns_match(
            actual,
            expected,
            tolerance=field_tolerance,
        ):
            return False

    return True


def event_partition_check(
    raw_count: int,
    result: dict,
) -> bool:
    """Verify that retained, redundant and quarantined IDs partition input."""

    combined = pd.concat(
        [
            result["retained"][["source_row_id"]],
            result["redundant"][["source_row_id"]],
            result["quarantined"][["source_row_id"]],
        ],
        ignore_index=True,
    )

    return bool(
        len(combined) == raw_count
        and combined["source_row_id"].is_unique
        and set(combined["source_row_id"])
        == set(range(raw_count))
    )


def reconcile_payment_summary(
    result: dict,
) -> bool:

    summary = result["summary"]

    retained = result["retained"]

    quarantined = result["quarantined"]

    expected = (
        retained.groupby("order_id")
        .agg(
            expected_records=("order_id", "size"),
            expected_valid_values=(
                "usable_payment_value", "count"
            ),
            expected_subtotal=(
                "usable_payment_value", observed_sum
            ),
        )
    )

    aligned = summary.set_index("order_id")

    expected_keys = set(
        retained["order_id"].dropna()
    ) | set(
        quarantined["order_id"].dropna()
    )

    if set(aligned.index) != expected_keys:
        return False

    expected = expected.reindex(aligned.index)

    excluded_counts = (
        quarantined["order_id"]
        .dropna()
        .value_counts()
        .reindex(aligned.index, fill_value=0)
    )

    expected_source_counts = (
        expected["expected_records"].fillna(0)
        + excluded_counts
    )

    return bool(
        numeric_columns_match(
            aligned["payment_record_count"],
            expected["expected_records"].fillna(0),
        )
        and numeric_columns_match(
            aligned["valid_payment_value_count"],
            expected["expected_valid_values"].fillna(0),
        )
        and numeric_columns_match(
            aligned["quarantined_payment_count"],
            excluded_counts,
        )
        and numeric_columns_match(
            aligned["source_payment_observation_count"],
            expected_source_counts,
        )
        and numeric_columns_match(
            aligned["recorded_payment_subtotal"],
            expected["expected_subtotal"],
            tolerance=FINANCIAL_TOLERANCE,
        )
        and financial_match(
            observed_sum(
                aligned["recorded_payment_subtotal"]
            ),
            observed_sum(
                retained["usable_payment_value"]
            ),
        )
    )


def reconcile_review_summary(
    result: dict,
) -> bool:

    retained = result["retained"]

    summary = result["summary"].set_index(
        "order_id"
    )

    expected = (
        retained.groupby("order_id")
        .agg(
            expected_records=("order_id", "size"),
            expected_scores=(
                "usable_review_score", "count"
            ),
            expected_average=(
                "usable_review_score", "mean"
            ),
            expected_comments=(
                "has_written_comment", "sum"
            ),
        )
    )

    if set(summary.index) != set(expected.index):
        return False

    expected = expected.reindex(summary.index)

    return bool(
        numeric_columns_match(
            summary["review_observation_count"],
            expected["expected_records"],
        )
        and numeric_columns_match(
            summary["valid_score_count"],
            expected["expected_scores"],
        )
        and numeric_columns_match(
            summary["written_comment_count"],
            expected["expected_comments"],
        )
        and numeric_columns_match(
            summary["average_review_score"],
            expected["expected_average"],
            tolerance=PERCENTAGE_TOLERANCE,
        )
    )


def build_orphan_report(
    clean_items: pd.DataFrame,
    orders: pd.DataFrame,
    payment_summary: pd.DataFrame,
    review_summary: pd.DataFrame,
) -> tuple[pd.DataFrame, dict]:
    """Account for child populations absent from source orders."""

    valid_order_ids = orders["order_id"]

    orphan_items = clean_items.loc[
        ~clean_items["order_id"].isin(valid_order_ids)
    ].copy()

    orphan_payments = payment_summary.loc[
        ~payment_summary["order_id"].isin(valid_order_ids)
    ].copy()

    orphan_reviews = review_summary.loc[
        ~review_summary["order_id"].isin(valid_order_ids)
    ].copy()

    report = pd.DataFrame([
        {
            "population": "Eligible order items",
            "orphan_orders": orphan_items[
                "order_id"
            ].nunique(),
            "orphan_observations": len(orphan_items),
            "observed_merchandise": orphan_items[
                "price"
            ].sum(),
            "observed_freight": orphan_items[
                "freight_value"
            ].sum(),
            "observed_payments": pd.NA,
        },
        {
            "population": "Payment source observations",
            "orphan_orders": len(orphan_payments),
            "orphan_observations": orphan_payments[
                "source_payment_observation_count"
            ].sum(),
            "observed_merchandise": pd.NA,
            "observed_freight": pd.NA,
            "observed_payments": (
                observed_sum(
                    orphan_payments[
                        "recorded_payment_subtotal"
                    ]
                )
                if not orphan_payments.empty
                else 0.0
            ),
        },
        {
            "population": "Retained review observations",
            "orphan_orders": len(orphan_reviews),
            "orphan_observations": orphan_reviews[
                "review_observation_count"
            ].sum(),
            "observed_merchandise": pd.NA,
            "observed_freight": pd.NA,
            "observed_payments": pd.NA,
        },
    ])

    return report, {
        "items": orphan_items,
        "payments": orphan_payments,
        "reviews": orphan_reviews,
    }


def reconcile_integration(
    clean_items: pd.DataFrame,
    integrated_items: pd.DataFrame,
    validated_orders: pd.DataFrame,
    integrated_orders: pd.DataFrame,
    payment_result: dict,
    review_result: dict,
    reports: dict,
    orphan_populations: dict,
) -> dict:
    """Reconcile source preservation, aggregates and child populations."""

    payment_summary = payment_result["summary"]
    review_summary = review_result["summary"]

    checks = {}

    checks["item_source_records_preserved"] = (
        source_preservation_check(
            clean_items,
            integrated_items,
            ["source_row_id"],
        )
    )

    checks["item_row_count"] = (
        len(clean_items) == len(integrated_items)
    )

    checks["item_business_key_unique"] = (
        not integrated_items.duplicated(
            subset=ITEM_KEY_COLUMNS
        ).any()
    )

    for column in ITEM_MONEY_COLUMNS:

        checks[f"item_{column}_total"] = financial_match(
            integrated_items[column].sum(),
            clean_items[column].sum(),
        )

    checks["source_orders_preserved"] = (
        source_preservation_check(
            validated_orders,
            integrated_orders,
            ["order_id"],
        )
    )

    checks["order_row_count"] = (
        len(validated_orders) == len(integrated_orders)
    )

    # Independently reconstruct the expected order totals.
    expected_items = summarize_item_orders(
        clean_items
    )

    checks["order_item_group_values"] = (
        verify_child_attachment(
            integrated_orders,
            expected_items,
            {
                "merchandise_value":
                    "item_merchandise_subtotal",
                "freight_charges":
                    "item_freight_subtotal",
                "combined_value":
                    "combined_item_value",
                "item_count":
                    "eligible_item_count",
                "distinct_sellers":
                    "distinct_sellers",
            },
            count_fields=(
                "eligible_item_count",
                "distinct_sellers",
            ),
            tolerance=FINANCIAL_TOLERANCE,
        )
    )

    matched_items = clean_items.loc[
        clean_items["order_id"].isin(
            validated_orders["order_id"]
        )
    ]

    checks["matched_item_merchandise"] = financial_match(
        integrated_orders["item_merchandise_subtotal"].sum(),
        matched_items["price"].sum(),
    )

    checks["matched_item_freight"] = financial_match(
        integrated_orders["item_freight_subtotal"].sum(),
        matched_items["freight_value"].sum(),
    )

    checks["matched_item_counts"] = (
        integrated_orders["eligible_item_count"].sum()
        == len(matched_items)
    )

    checks["item_population_partition"] = (
        len(matched_items)
        + len(orphan_populations["items"])
        == len(clean_items)
    )

    checks["item_merchandise_with_orphans"] = financial_match(
        integrated_orders["item_merchandise_subtotal"].sum()
        + orphan_populations["items"]["price"].sum(),
        clean_items["price"].sum(),
    )

    checks["item_freight_with_orphans"] = financial_match(
        integrated_orders["item_freight_subtotal"].sum()
        + orphan_populations["items"]["freight_value"].sum(),
        clean_items["freight_value"].sum(),
    )

    # Validate source-event partitions.
    checks["payment_source_partition"] = (
        event_partition_check(
            payment_result["audit"]["raw_rows"],
            payment_result,
        )
    )

    checks["review_source_partition"] = (
        event_partition_check(
            review_result["audit"]["raw_rows"],
            review_result,
        )
    )

    checks["payment_summary_reconciliation"] = (
        reconcile_payment_summary(payment_result)
    )

    checks["review_summary_reconciliation"] = (
        reconcile_review_summary(review_result)
    )

    checks["attached_payment_groups"] = (
        verify_child_attachment(
            integrated_orders,
            payment_summary,
            {
                "recorded_payment_subtotal":
                    "recorded_payment_subtotal",
                "payment_record_count":
                    "payment_record_count",
                "valid_payment_value_count":
                    "valid_payment_value_count",
                "source_payment_observation_count":
                    "source_payment_observation_count",
            },
            count_fields=(
                "payment_record_count",
                "valid_payment_value_count",
                "source_payment_observation_count",
            ),
            tolerance=FINANCIAL_TOLERANCE,
        )
    )

    checks["attached_review_groups"] = (
        verify_child_attachment(
            integrated_orders,
            review_summary,
            {
                "review_observation_count":
                    "review_observation_count",
                "valid_score_count":
                    "valid_score_count",
                "average_review_score":
                    "average_review_score",
                "written_comment_count":
                    "written_comment_count",
            },
            count_fields=(
                "review_observation_count",
                "valid_score_count",
                "written_comment_count",
            ),
            tolerance=PERCENTAGE_TOLERANCE,
        )
    )

    # Summing observed contributions across partitions
    # is an accounting check, not a claim of full coverage.
    checks["payment_value_with_orphans"] = financial_match(
        integrated_orders["recorded_payment_subtotal"].sum()
        + orphan_populations["payments"][
            "recorded_payment_subtotal"
        ].sum(),
        payment_summary["recorded_payment_subtotal"].sum(),
    )

    checks["payment_counts_with_orphans"] = (
        integrated_orders[
            "source_payment_observation_count"
        ].sum()
        + orphan_populations["payments"][
            "source_payment_observation_count"
        ].sum()
        == payment_summary[
            "source_payment_observation_count"
        ].sum()
    )

    checks["review_counts_with_orphans"] = (
        integrated_orders[
            "review_observation_count"
        ].sum()
        + orphan_populations["reviews"][
            "review_observation_count"
        ].sum()
        == review_summary[
            "review_observation_count"
        ].sum()
    )

    # Reconcile every full-population commercial report.
    dimension_reports = {
        "category": reports["categories"],
        "customer_geography": reports["customer_geography"],
        "seller_geography": reports["seller_geography"],
        "state_relationship": reports["state_relationships"],
        "item_status": reports["order_status"][
            "item_status_summary"
        ],
    }

    for name, summary in dimension_reports.items():

        checks[f"{name}_merchandise_total"] = financial_match(
            summary["merchandise_value"].sum(),
            clean_items["price"].sum(),
        )

        checks[f"{name}_freight_total"] = financial_match(
            summary["freight_charges"].sum(),
            clean_items["freight_value"].sum(),
        )

        checks[f"{name}_item_count"] = (
            summary["item_count"].sum()
            == len(clean_items)
        )

    checks["order_status_count"] = (
        reports["order_status"][
            "order_status_summary"
        ]["order_count"].sum()
        == len(validated_orders)
    )

    checks = {
        name: bool(passed)
        for name, passed in checks.items()
    }

    return {
        "checks": checks,
        "all_passed": all(checks.values()),
    }

# ============================================================
# COMPLETE ANALYTICAL WORKFLOW
# ============================================================

def build_analysis(
    datasets: dict[str, pd.DataFrame],
    clean_items: pd.DataFrame,
    redundant_items: pd.DataFrame,
    quarantined_items: pd.DataFrame,
    *,
    item_aggregator=None,
) -> dict:
    """Construct and reconcile all integrated analytical outputs."""

    references, reference_audit, reference_redundant = (
        validate_reference_tables(datasets)
    )

    relationship_audit = build_relationship_audit(
        clean_items,
        datasets,
        references,
    )

    integrated_items, item_join_audit = (
        build_integrated_items(
            clean_items,
            references,
        )
    )

    payment_result = aggregate_payments(
        datasets["payments"]
    )

    review_result = aggregate_reviews(
        datasets["reviews"]
    )

    integrated_orders, order_join_audit = (
        build_integrated_orders(
            references,
            clean_items,
            redundant_items,
            quarantined_items,
            payment_result["summary"],
            review_result["summary"],
            item_aggregator=item_aggregator,
        )
    )

    orphan_report, orphan_populations = (
        build_orphan_report(
            clean_items,
            references["orders"],
            payment_result["summary"],
            review_result["summary"],
        )
    )

    reports = build_business_reports(
        integrated_items,
        integrated_orders,
        payment_result,
    )

    reconciliation = reconcile_integration(
        clean_items,
        integrated_items,
        references["orders"],
        integrated_orders,
        payment_result,
        review_result,
        reports,
        orphan_populations,
    )

    return {
        "references": references,
        "reference_audit": reference_audit,
        "reference_redundant": reference_redundant,
        "relationship_audit": relationship_audit,
        "integrated_items": integrated_items,
        "integrated_orders": integrated_orders,
        "item_join_audit": item_join_audit,
        "order_join_audit": order_join_audit,
        "payment_result": payment_result,
        "review_result": review_result,
        "orphan_report": orphan_report,
        "orphan_populations": orphan_populations,
        "reports": reports,
        "reconciliation": reconciliation,
    }


# ============================================================
# TASK 10A: PROFESSIONAL REPORTING
# ============================================================

def print_metrics(metrics: dict) -> None:

    for name, value in metrics.items():

        if isinstance(
            value,
            (pd.DataFrame, pd.Series, dict, list),
        ):
            continue

        label = name.replace("_", " ").capitalize()

        if pd.isna(value):

            formatted = "N/A"

        elif name.endswith("_pct"):

            formatted = format_percentage(value)

        elif isinstance(value, (bool, np.bool_)):

            formatted = str(value)

        elif isinstance(value, (int, np.integer)):

            formatted = f"{value:,}"

        elif isinstance(value, (float, np.floating)):

            formatted = f"{value:,.2f}"

        else:

            formatted = str(value)

        print(f"{label:<48}: {formatted}")


def print_reconciliation(reconciliation: dict) -> None:

    print_section("FINANCIAL AND INTEGRATION RECONCILIATION")

    for name, passed in reconciliation["checks"].items():

        label = name.replace("_", " ").capitalize()

        result = "PASS" if passed else "FAIL"

        print(f"{label:<58}: {result}")

    overall = (
        "PASS"
        if reconciliation["all_passed"]
        else "FAIL"
    )

    print(f"\nOverall reconciliation: {overall}")


def print_integration_report(results: dict) -> None:

    items = results["integrated_items"]
    orders = results["integrated_orders"]
    reports = results["reports"]

    print_section("1. INTEGRATED ANALYTICAL POPULATIONS")

    print(f"Integrated item records: {len(items):,}")
    print(f"Integrated order records: {len(orders):,}")

    print(
        "Recorded merchandise value: "
        f"{format_currency(items['price'].sum())}"
    )

    print(
        "Recorded freight charges: "
        f"{format_currency(items['freight_value'].sum())}"
    )

    print(
        "Observed recorded payments attached to orders: "
        f"{format_currency(observed_sum(
            orders['recorded_payment_subtotal']
        ))}"
    )

    print_section("2. REFERENCE TABLE KEY VALIDATION")

    print_table(results["reference_audit"])

    print(
        "\nOrder-associated customer_id unique in orders:",
        results["references"]["orders"][
            "customer_id"
        ].is_unique,
    )

    print_section("3. FOREIGN-KEY RELATIONSHIP AUDIT")

    print_table(results["relationship_audit"])

    print_section("4. JOIN STAGE AUDITS")

    item_audit_columns = [
        "join_name",
        "input_rows",
        "output_rows",
        "matched_rows",
        "unmatched_rows",
        "record_match_pct",
        "distinct_key_match_pct",
        "price_unmatched",
        "price_match_pct",
    ]

    print("\nItem-level enrichment:")

    print_table(
        results["item_join_audit"][
            item_audit_columns
        ]
    )

    order_audit_columns = [
        "join_name",
        "input_rows",
        "output_rows",
        "matched_rows",
        "unmatched_rows",
        "record_match_pct",
        "source_preserved",
    ]

    print("\nOrder-level enrichment:")

    print_table(
        results["order_join_audit"][
            order_audit_columns
        ]
    )

    print_section("5. PAYMENT AND REVIEW QUALITY")

    print("\nPayment observation audit:")
    print_metrics(results["payment_result"]["audit"])

    print("\nReview observation audit:")
    print_metrics(results["review_result"]["audit"])

    print("\nOrphan child populations:")
    print_table(results["orphan_report"])

    print("\nItem coverage by order:")

    print(
        orders["item_coverage_status"]
        .value_counts(dropna=False)
        .to_string()
    )

    print_section("6. PRODUCT CATEGORY PERFORMANCE")

    print_table(
        reports["categories"],
        TOP_N,
    )

    print_section("7. GEOGRAPHIC PERFORMANCE")

    print("\nCustomer geography:")
    print_table(
        reports["customer_geography"],
        TOP_N,
    )

    print("\nSeller geography:")
    print_table(
        reports["seller_geography"],
        TOP_N,
    )

    print("\nCustomer-seller state relationships:")
    print_table(reports["state_relationships"])

    print_section("8. ORDER STATUS AND CUSTOMER RETENTION")

    print("\nRecorded item activity by order status:")

    print_table(
        reports["order_status"][
            "item_status_summary"
        ]
    )

    print("\nSource orders by order status:")

    print_table(
        reports["order_status"][
            "order_status_summary"
        ]
    )

    print("\nDelivered activity:")

    print_metrics(reports["order_status"])

    print("\nDelivered-order customer analysis:")

    print_metrics(reports["repeat_customers"])

    print("\nAll-order customer analysis:")

    print_metrics(reports["all_order_customers"])

    print_section("9. PAYMENT DIFFERENCES AND SATISFACTION")

    payment_metrics = reports["payment_differences"]

    print("\nPayment comparison metrics:")

    print_metrics(payment_metrics)

    difference_table = payment_metrics[
        "difference_table"
    ]

    if not difference_table.empty:

        print("\nLargest observed payment differences:")

        columns = [
            "order_id",
            "order_status",
            "combined_item_value",
            "recorded_payment_subtotal",
            "payment_difference",
        ]

        print_table(
            difference_table[columns],
            TOP_N,
        )

    else:

        print(
            "\nNo above-tolerance differences identified "
            "among comparable orders."
        )

        if payment_metrics["comparable_orders"] == 0:

            print(
                "No orders met the comparison "
                "coverage requirements."
            )

    print("\nCustomer satisfaction metrics:")

    print_metrics(reports["reviews"])

    print_section("10. ATTRIBUTE COVERAGE AND BUSINESS LIMITATIONS")

    print_table(reports["attribute_coverage"])

    print_reconciliation(
        results["reconciliation"]
    )

    print_section("BUSINESS INTERPRETATION")

    known_categories = reports["categories"].loc[
        reports["categories"]["reporting_category"]
        .ne(UNKNOWN_CATEGORY)
    ]

    if not known_categories.empty:

        leading_category = known_categories.iloc[0]

        print(
            "Leading attributed merchandise category: "
            f"{leading_category['reporting_category']}"
        )

        print(
            "Recorded merchandise value: "
            f"{format_currency(
                leading_category['merchandise_value']
            )}"
        )

    limitations = [
        "Merchandise value is not recognized corporate revenue.",
        "Recorded freight charges are not actual logistics costs.",
        "Payment subtotals do not establish settlement or profit.",
        "Missing payment amounts are not confirmed zero payments.",
        "Repeat purchase rates depend on the observation period.",
        "Review scores describe order-level satisfaction.",
        "Unresolved review identities can influence satisfaction metrics.",
        "State relationships do not establish transportation distance.",
        "Unknown attribution remains included in commercial totals.",
        "Observed source coverage is not proof of real-world completeness.",
        "Coverage issues may overlap and should not be added blindly.",
    ]

    for limitation in limitations:

        print(f"- {limitation}")


# ============================================================
# TASK 10B: CONTROLLED TEST DATA
# ============================================================

def build_test_datasets() -> dict[str, pd.DataFrame]:

    return {
        "order_items": pd.DataFrame({
            "order_id": [
                "A001", "A001", "A002", "A003",
            ],
            "order_item_id": [1, 2, 1, 1],
            "product_id": [
                "P001", "P002", "P001", "P999",
            ],
            "seller_id": [
                "S001", "S002", "S001", "S002",
            ],
            "price": [100, 200, 300, 400],
            "freight_value": [10, 20, 30, 40],
            "source_row_id": [0, 1, 2, 3],
        }),

        "orders": pd.DataFrame({
            "order_id": [
                "A001", "A002", "A003", "A004",
            ],
            "customer_id": [
                "C001", "C002", "C003", "C004",
            ],
            "order_status": [
                "delivered", "delivered",
                "canceled", "shipped",
            ],
        }),

        "customers": pd.DataFrame({
            "customer_id": [
                "C001", "C002", "C003", "C004",
            ],
            "customer_unique_id": [
                "U001", "U001", "U002", "U003",
            ],
            "customer_state": [
                "SP", "SP", "RJ", "MG",
            ],
        }),

        "products": pd.DataFrame({
            "product_id": ["P001", "P002"],
            "product_category_name": [
                "livros", "eletronicos",
            ],
        }),

        "translations": pd.DataFrame({
            "product_category_name": [
                "livros", "eletronicos",
            ],
            "product_category_name_english": [
                "books", "electronics",
            ],
        }),

        "sellers": pd.DataFrame({
            "seller_id": ["S001", "S002"],
            "seller_state": ["SP", "RJ"],
        }),

        "payments": pd.DataFrame({
            "order_id": [
                "A001", "A001", "A002", "A004",
            ],
            "payment_sequential": [1, 2, 1, 1],
            "payment_type": [
                "credit_card", "voucher",
                "credit_card", "boleto",
            ],
            "payment_value": [150, 180, 330, 50],
        }),

        "reviews": pd.DataFrame({
            "review_id": [
                "R001", "R002", "R003", "R004",
            ],
            "order_id": [
                "A001", "A001", "A002", "A004",
            ],
            "review_score": [5, 3, 1, 7],
            "review_comment_message": [
                "Excellent", None,
                "Disappointed", None,
            ],
        }),
    }


def run_fixture_analysis(
    datasets: dict,
    quarantined_items: pd.DataFrame | None = None,
) -> dict:
    """Run aggregation tests on already cleaned synthetic items."""

    clean = datasets["order_items"].copy()

    for column in [
        "order_id", "product_id", "seller_id"
    ]:
        clean[column] = clean[column].astype("string")

    empty_items = clean.iloc[0:0].copy()

    if quarantined_items is None:
        quarantined_items = empty_items.copy()

    results = build_analysis(
        datasets,
        clean,
        empty_items.copy(),
        quarantined_items,
    )

    assert results["reconciliation"]["all_passed"]

    return results


def expect_failure(function, *args, **kwargs) -> None:
    """Verify that an intentionally invalid operation is rejected."""

    try:

        function(*args, **kwargs)

    except (ValueError, TypeError, pd.errors.MergeError):

        return

    raise AssertionError(
        "Invalid integration was unexpectedly accepted."
    )


# ============================================================
# TASK 10C: AUTOMATED INTEGRATION TESTS
# ============================================================

def run_integration_tests() -> None:

    print_section("AUTOMATED INTEGRATION TESTS")

    datasets = build_test_datasets()

    snapshots = {
        name: df.copy(deep=True)
        for name, df in datasets.items()
    }

    results = run_fixture_analysis(datasets)

    items = results["integrated_items"]

    orders = results["integrated_orders"]

    reports = results["reports"]

    # --------------------------------------------------------
    # TEST 1: Item population and financial preservation
    # --------------------------------------------------------

    assert len(items) == 4
    assert items["source_row_id"].is_unique

    assert not items.duplicated(
        subset=ITEM_KEY_COLUMNS
    ).any()

    assert financial_match(
        items["price"].sum(),
        1000,
    )

    assert financial_match(
        items["freight_value"].sum(),
        100,
    )

    # --------------------------------------------------------
    # TEST 2: Product join coverage
    # --------------------------------------------------------

    product_audit = (
        results["item_join_audit"]
        .set_index("join_name")
        .loc["item_product"]
    )

    assert product_audit["matched_rows"] == 3
    assert product_audit["unmatched_rows"] == 1

    assert isclose(
        product_audit["record_match_pct"],
        75.0,
    )

    assert financial_match(
        product_audit["price_unmatched"],
        400,
    )

    assert isclose(
        product_audit["price_match_pct"],
        60.0,
    )

    # --------------------------------------------------------
    # TEST 3: Product category values
    # --------------------------------------------------------

    categories = reports["categories"].set_index(
        "reporting_category"
    )

    assert categories.loc[
        "books", "merchandise_value"
    ] == 400

    assert categories.loc[
        "electronics", "merchandise_value"
    ] == 200

    assert categories.loc[
        UNKNOWN_CATEGORY, "merchandise_value"
    ] == 400

    # --------------------------------------------------------
    # TEST 4: Full order population and missing subtotals
    # --------------------------------------------------------

    assert len(orders) == 4

    order_lookup = orders.set_index("order_id")

    assert not order_lookup.loc[
        "A004", "has_eligible_items"
    ]

    assert pd.isna(
        order_lookup.loc[
            "A004", "combined_item_value"
        ]
    )

    assert pd.isna(
        order_lookup.loc[
            "A003", "recorded_payment_subtotal"
        ]
    )

    # --------------------------------------------------------
    # TEST 5: Payment pre-aggregation
    # --------------------------------------------------------

    assert financial_match(
        orders["recorded_payment_subtotal"].sum(),
        710,
    )

    assert order_lookup.loc[
        "A001", "payment_record_count"
    ] == 2

    assert financial_match(
        order_lookup.loc[
            "A001", "recorded_payment_subtotal"
        ],
        330,
    )

    assert orders[
        "has_payment_observations"
    ].sum() == 3

    assert reports["payment_differences"][
        "comparable_orders"
    ] == 2

    assert reports["payment_differences"][
        "orders_with_material_difference"
    ] == 0

    # --------------------------------------------------------
    # TEST 6: Review pre-aggregation
    # --------------------------------------------------------

    assert order_lookup.loc[
        "A001", "review_observation_count"
    ] == 2

    assert isclose(
        order_lookup.loc[
            "A001", "average_review_score"
        ],
        4.0,
    )

    assert pd.isna(
        order_lookup.loc[
            "A004", "average_review_score"
        ]
    )

    assert reports["reviews"][
        "orders_with_usable_scores"
    ] == 2

    assert isclose(
        reports["reviews"][
            "order_weighted_average_score"
        ],
        2.5,
    )

    assert isclose(
        reports["reviews"][
            "observation_weighted_average_score"
        ],
        3.0,
    )

    # --------------------------------------------------------
    # TEST 7: Delivered-order analysis
    # --------------------------------------------------------

    assert financial_match(
        reports["order_status"][
            "delivered_merchandise_value"
        ],
        600,
    )

    assert reports["order_status"][
        "delivered_order_count"
    ] == 2

    # --------------------------------------------------------
    # TEST 8: Correct customer identity
    # --------------------------------------------------------

    assert reports["all_order_customers"][
        "distinct_customers"
    ] == 3

    assert reports["repeat_customers"][
        "distinct_customers"
    ] == 1

    assert isclose(
        reports["repeat_customers"][
            "repeat_purchase_pct"
        ],
        100.0,
    )

    # --------------------------------------------------------
    # TEST 9: Conflicting reference key rejection
    # --------------------------------------------------------

    bad = build_test_datasets()

    bad["products"] = pd.concat(
        [
            bad["products"],
            pd.DataFrame({
                "product_id": ["P001"],
                "product_category_name": ["furniture"],
            }),
        ],
        ignore_index=True,
    )

    expect_failure(
        validate_reference_tables,
        bad,
    )

    # --------------------------------------------------------
    # TEST 10: Missing right-side lookup key rejection
    # --------------------------------------------------------

    bad = build_test_datasets()

    bad["products"].loc[0, "product_id"] = None

    expect_failure(
        validate_reference_tables,
        bad,
    )

    # --------------------------------------------------------
    # TEST 11: Exact redundant reference record
    # --------------------------------------------------------

    redundant_reference = build_test_datasets()

    redundant_reference["products"] = pd.concat(
        [
            redundant_reference["products"],
            redundant_reference["products"].iloc[[0]],
        ],
        ignore_index=True,
    )

    redundant_result = run_fixture_analysis(
        redundant_reference
    )

    assert len(
        redundant_result["reference_redundant"]["products"]
    ) == 1

    # --------------------------------------------------------
    # TEST 12: Missing optional product category
    # --------------------------------------------------------

    missing_category = build_test_datasets()

    missing_category["products"].loc[
        0, "product_category_name"
    ] = None

    missing_result = run_fixture_analysis(
        missing_category
    )

    missing_items = missing_result[
        "integrated_items"
    ]

    matched_without_category = missing_items.loc[
        missing_items["product_id"].eq("P001")
    ]

    assert matched_without_category[
        "item_product_match"
    ].eq("both").all()

    assert matched_without_category[
        "reporting_category"
    ].eq(UNKNOWN_CATEGORY).all()

    # --------------------------------------------------------
    # TEST 13: Portuguese category fallback
    # --------------------------------------------------------

    untranslated = build_test_datasets()

    untranslated["translations"] = (
        untranslated["translations"].iloc[[0]].copy()
    )

    untranslated_result = run_fixture_analysis(
        untranslated
    )

    fallback = untranslated_result[
        "integrated_items"
    ].loc[
        lambda df: df["product_id"].eq("P002")
    ]

    assert fallback[
        "reporting_category"
    ].eq("eletronicos").all()

    assert fallback[
        "category_translation_status"
    ].eq("portuguese_fallback").all()

    # --------------------------------------------------------
    # TEST 14: Partial item coverage
    # --------------------------------------------------------

    quarantined = pd.DataFrame({
        "order_id": ["A001"],
        "source_row_id": [4],
    })

    partial_result = run_fixture_analysis(
        build_test_datasets(),
        quarantined_items=quarantined,
    )

    partial_orders = partial_result[
        "integrated_orders"
    ].set_index("order_id")

    assert partial_orders.loc[
        "A001", "item_coverage_status"
    ] == "partial_item_coverage"

    assert not partial_orders.loc[
        "A001", "item_coverage_suitable"
    ]

    assert partial_result["reports"][
        "payment_differences"
    ]["comparable_orders"] == 1

    # --------------------------------------------------------
    # TEST 15: Orphan payment observation
    # --------------------------------------------------------

    orphan_payment = build_test_datasets()

    orphan_payment["payments"] = pd.concat(
        [
            orphan_payment["payments"],
            pd.DataFrame({
                "order_id": ["A999"],
                "payment_sequential": [1],
                "payment_type": ["credit_card"],
                "payment_value": [90],
            }),
        ],
        ignore_index=True,
    )

    orphan_result = run_fixture_analysis(
        orphan_payment
    )

    assert financial_match(
        orphan_result["orphan_populations"]["payments"][
            "recorded_payment_subtotal"
        ].sum(),
        90,
    )

    # --------------------------------------------------------
    # TEST 16: Conflicting payment business key
    # --------------------------------------------------------

    conflicting_payment = datasets["payments"].copy()

    conflicting_payment = pd.concat(
        [
            conflicting_payment,
            pd.DataFrame({
                "order_id": ["A001"],
                "payment_sequential": [1],
                "payment_type": ["credit_card"],
                "payment_value": [999],
            }),
        ],
        ignore_index=True,
    )

    payment_result = aggregate_payments(
        conflicting_payment
    )

    assert len(payment_result["quarantined"]) == 2

    payment_lookup = payment_result[
        "summary"
    ].set_index("order_id")

    assert not payment_lookup.loc[
        "A001", "payment_coverage_complete"
    ]

    assert financial_match(
        payment_lookup.loc[
            "A001", "recorded_payment_subtotal"
        ],
        180,
    )

    assert reconcile_payment_summary(
        payment_result
    )

    # --------------------------------------------------------
    # TEST 17: All-missing payment amounts
    # --------------------------------------------------------

    missing_amount = build_test_datasets()

    missing_amount["payments"]["payment_value"] = pd.NA

    missing_amount_result = run_fixture_analysis(
        missing_amount
    )

    missing_payment_summary = missing_amount_result[
        "payment_result"
    ]["summary"]

    assert missing_payment_summary[
        "recorded_payment_subtotal"
    ].isna().all()

    assert not missing_payment_summary[
        "payment_coverage_complete"
    ].any()

    # --------------------------------------------------------
    # TEST 18: Overlapping non-key columns
    # --------------------------------------------------------

    left = pd.DataFrame({
        "id": ["A"],
        "price": [100],
    })

    right = pd.DataFrame({
        "id": ["A"],
        "price": [200],
    })

    expect_failure(
        audited_left_join,
        left,
        right,
        keys=["id"],
        name="invalid_overlap",
        cardinality="one_to_one",
        identity_columns=["id"],
        additive_columns=["price"],
    )

    # --------------------------------------------------------
    # TEST 19: Original source inputs remain unchanged
    # --------------------------------------------------------

    for name, original in snapshots.items():

        pd.testing.assert_frame_equal(
            original,
            datasets[name],
        )

    # --------------------------------------------------------
    # TEST 20: Detect offsetting order-level allocation errors
    # --------------------------------------------------------

    incorrect_orders = orders.copy()

    incorrect_orders.loc[
        incorrect_orders["order_id"].eq("A001"),
        "item_merchandise_subtotal",
    ] += 50

    incorrect_orders.loc[
        incorrect_orders["order_id"].eq("A002"),
        "item_merchandise_subtotal",
    ] -= 50

    assert financial_match(
        incorrect_orders["item_merchandise_subtotal"].sum(),
        orders["item_merchandise_subtotal"].sum(),
    )

    expected_items = summarize_item_orders(
        datasets["order_items"]
    )

    assert not verify_child_attachment(
        incorrect_orders,
        expected_items,
        {
            "merchandise_value":
                "item_merchandise_subtotal",
        },
        tolerance=FINANCIAL_TOLERANCE,
    )

    # --------------------------------------------------------
    # TEST 21: Orphan order-item observation
    # --------------------------------------------------------

    orphan_item = build_test_datasets()

    orphan_item["order_items"] = pd.concat(
        [
            orphan_item["order_items"],
            pd.DataFrame({
                "order_id": ["A999"],
                "order_item_id": [1],
                "product_id": ["P001"],
                "seller_id": ["S001"],
                "price": [50],
                "freight_value": [5],
                "source_row_id": [4],
            }),
        ],
        ignore_index=True,
    )

    orphan_item_result = run_fixture_analysis(
        orphan_item
    )

    assert len(
        orphan_item_result["integrated_items"]
    ) == 5

    assert len(
        orphan_item_result["integrated_orders"]
    ) == 4

    assert financial_match(
        orphan_item_result["orphan_populations"]["items"][
            "price"
        ].sum(),
        50,
    )

    # --------------------------------------------------------
    # TEST 22: Orphan review observation
    # --------------------------------------------------------

    orphan_review = build_test_datasets()

    orphan_review["reviews"] = pd.concat(
        [
            orphan_review["reviews"],
            pd.DataFrame({
                "review_id": ["R999"],
                "order_id": ["A999"],
                "review_score": [5],
                "review_comment_message": ["Good"],
            }),
        ],
        ignore_index=True,
    )

    orphan_review_result = run_fixture_analysis(
        orphan_review
    )

    assert (
        orphan_review_result["orphan_populations"]["reviews"][
            "review_observation_count"
        ].sum()
        == 1
    )

    print_section("AUTOMATED TEST RESULTS")

    print("All 22 test groups passed successfully.")


# ============================================================
# MAIN WORKFLOW
# ============================================================

def main() -> None:

    from seller_performance_analyzer import (
        aggregate_orders,
    )

    print_section("OLIST MULTI-DATASET INTEGRATION ANALYSIS")

    datasets = load_all_datasets()

    print_section("SOURCE DATASET INVENTORY")

    for name, df in datasets.items():

        print(
            f"{name:<20}: "
            f"{len(df):>10,} rows, "
            f"{df.shape[1]:>3} columns"
        )

    clean, redundant, quarantined = prepare_order_items(
        datasets["order_items"]
    )

    print_section("ORDER-ITEM SOURCE RECONCILIATION")

    print(f"Eligible items: {len(clean):,}")
    print(f"Redundant items: {len(redundant):,}")
    print(f"Quarantined items: {len(quarantined):,}")

    results = build_analysis(
        datasets,
        clean,
        redundant,
        quarantined,
        item_aggregator=aggregate_orders,
    )

    if not results["reconciliation"]["all_passed"]:

        print_reconciliation(
            results["reconciliation"]
        )

        raise ValueError(
            "Required integration reconciliation failed."
        )

    print_integration_report(results)

    print_section("ANALYSIS COMPLETE")

    print("Required integration checks passed.")
    print("Original source files remain unchanged.")


# ============================================================
# PROGRAM ENTRY POINT
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Olist multi-dataset integration analyzer."
    )

    parser.add_argument(
        "--test",
        action="store_true",
        help="Run controlled integration tests.",
    )

    arguments = parser.parse_args()

    if arguments.test:

        run_integration_tests()

    else:

        main()
