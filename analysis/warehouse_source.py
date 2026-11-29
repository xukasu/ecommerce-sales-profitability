"""Validate the Olist extract and map accepted records to warehouse tables."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from hashlib import file_digest, sha256
from io import BytesIO
from pathlib import Path

import pandas as pd

from dataset_integration_analyzer import (
    DATASET_FILES,
    as_text,
    build_analysis,
    prepare_order_items,
)
from temporal_performance_analyzer import convert_order_timestamps


CENT = Decimal("0.01")
MAX_AMOUNT = Decimal("9999999999999999.99")
MAX_INTEGER = 2**31 - 1


@dataclass(frozen=True)
class WarehouseSnapshot:
    """The canonical records and source audit for a single input version."""

    source_version: str
    tables: dict[str, pd.DataFrame]
    exclusions: dict[str, int]


def load_snapshot(raw_dir: Path) -> WarehouseSnapshot:
    """Parse the eight required files and verify their digests after preparation."""
    raw_dir = Path(raw_dir)
    datasets = {}
    digests = {}
    version = sha256()
    for dataset, filename in sorted(DATASET_FILES.items(), key=lambda entry: entry[1]):
        payload = (raw_dir / filename).read_bytes()
        digest = sha256(payload).digest()
        digests[filename] = digest
        version.update(filename.encode("utf-8") + b"\0" + digest)
        datasets[dataset] = pd.read_csv(
            BytesIO(payload), dtype="string", keep_default_na=False, na_values=[""]
        )

    snapshot = prepare_snapshot(datasets, f"olist-sha256:{version.hexdigest()}")
    for filename, digest in digests.items():
        with (raw_dir / filename).open("rb") as source:
            if file_digest(source, "sha256").digest() != digest:
                raise ValueError(f"Source file changed during preparation: {filename}")
    return snapshot


def exact_money(values: pd.Series, label: str) -> pd.Series:
    """Keep source cents exactly and enforce the database's currency range."""
    amounts = []
    for position, value in zip(values.index, values, strict=True):
        try:
            amount = Decimal(str(value))
        except InvalidOperation as error:
            raise ValueError(f"{label}: invalid amount at source row {position}") from error
        if not amount.is_finite() or not 0 <= amount <= MAX_AMOUNT:
            raise ValueError(f"{label}: amount out of range at source row {position}")
        cents = amount.quantize(CENT)
        if amount != cents:
            raise ValueError(f"{label}: fractional cent at source row {position}")
        amounts.append(cents)
    return pd.Series(amounts, index=values.index, dtype="object")


def validated_integer(values: pd.Series, label: str) -> pd.Series:
    """Check that upstream integer observations fit the warehouse column."""
    if values.isna().any() or (~values.between(1, MAX_INTEGER)).any():
        raise ValueError(f"{label}: expected a positive signed 32-bit integer")
    return values.astype("Int64")


def parse_installment(value: object) -> int | None:
    """Keep recorded nonnegative whole installment counts within SQL integer range."""
    if pd.isna(value):
        return None
    try:
        amount = Decimal(str(value))
    except InvalidOperation:
        return None
    if not amount.is_finite() or not 0 <= amount <= MAX_INTEGER:
        return None
    return int(amount) if amount == amount.to_integral_value() else None


def extend_item_dimension(
    lookup: pd.DataFrame, items: pd.DataFrame, key: str
) -> tuple[pd.DataFrame, int]:
    """Use the item source ID when the optional lookup metadata is unavailable."""
    unrepresented = items.loc[~items[key].isin(lookup[key]), [key]].drop_duplicates()
    if unrepresented.empty:
        return lookup, 0

    missing_attributes = {
        column: pd.Series(pd.NA, index=unrepresented.index, dtype=lookup[column].dtype)
        for column in lookup.columns
        if column != key
    }
    dimension = pd.concat(
        [lookup, unrepresented.assign(**missing_attributes)], ignore_index=True
    )
    return dimension, len(unrepresented)


def date_values(timestamps: pd.Series) -> pd.Series:
    """Produce nullable SQL date values from timezone-naive source timestamps."""
    dates = timestamps.dt.date.astype("object")
    return dates.where(timestamps.notna(), None)


def payment_records(
    result: dict, order_ids: pd.Series
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Keep retained payments with an order and a usable, exact source amount."""
    retained = result["retained"]
    attachable = retained.loc[retained["order_id"].isin(order_ids)]
    eligible = attachable.loc[attachable["usable_payment_value"].notna()]
    installments = eligible.get(
        "payment_installments", pd.Series(pd.NA, index=eligible.index, dtype="string")
    )
    installments = pd.array([parse_installment(value) for value in installments], dtype="Int64")
    payments = pd.DataFrame({
        "order_id": eligible["order_id"],
        "payment_sequential": validated_integer(
            eligible["parsed_payment_sequence"], "Payment sequence"
        ),
        "payment_type": eligible["known_payment_type"],
        "payment_installments": installments,
        "payment_value_brl": exact_money(eligible["payment_value"], "Payment amount"),
    })
    return payments.reset_index(drop=True), {
        "payment_redundant_rows": len(result["redundant"]),
        "payment_quarantined_rows": len(result["quarantined"]),
        "payment_orphaned_rows": len(retained) - len(attachable),
        "payment_unusable_amount_rows": len(attachable) - len(eligible),
        "payment_unavailable_installment_rows": int(payments["payment_installments"].isna().sum()),
    }


def review_records(
    result: dict, order_ids: pd.Series
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Keep exact score sums, observation counts, and source identity flags."""
    retained = result["retained"]
    attachable = retained.loc[retained["order_id"].isin(order_ids)]
    reviews = (
        attachable.groupby("order_id", as_index=False, sort=False)
        .agg(
            review_observation_count=("usable_review_score", "size"),
            valid_review_count=("usable_review_score", "count"),
            review_score_sum=("usable_review_score", "sum"),
        )
        .merge(
            result["summary"][["order_id", "review_identity_issue"]],
            on="order_id",
            how="left",
            validate="one_to_one",
        )
    )
    reviews["review_observation_count"] = validated_integer(
        reviews["review_observation_count"], "Review observation count"
    )
    reviews["review_score_sum"] = reviews["review_score_sum"].astype("Int64")
    if reviews["review_identity_issue"].isna().any():
        raise ValueError("An accepted review is missing its source identity flag")
    return reviews, {
        "review_redundant_rows": len(result["redundant"]),
        "review_quarantined_rows": len(result["quarantined"]),
        "review_orphaned_rows": len(retained) - len(attachable),
        "review_unusable_score_rows": int(attachable["usable_review_score"].isna().sum()),
    }


def prepare_snapshot(
    datasets: dict[str, pd.DataFrame], source_version: str
) -> WarehouseSnapshot:
    """Reconcile the analytical source and prepare a warehouse snapshot without writing."""
    if not source_version.strip():
        raise ValueError("Source version must be nonblank")
    missing = DATASET_FILES.keys() - datasets.keys()
    if missing:
        raise ValueError(f"Missing required source datasets: {', '.join(sorted(missing))}")

    clean, redundant, quarantined = prepare_order_items(datasets["order_items"])
    integrated = build_analysis(datasets, clean, redundant, quarantined)
    reconciliation = integrated["reconciliation"]
    if not reconciliation["all_passed"]:
        failed = [name for name, passed in reconciliation["checks"].items() if not passed]
        raise ValueError(f"Integrated source reconciliation failed: {', '.join(failed)}")

    references = integrated["references"]
    item_source = integrated["integrated_items"]
    order_source = integrated["integrated_orders"]
    order_ids = order_source["order_id"]
    orphaned_items = ~item_source["order_id"].isin(order_ids)
    if orphaned_items.any():
        raise ValueError(f"{int(orphaned_items.sum())} eligible order items have no source order")

    parsed, timestamp_audit = convert_order_timestamps(order_source)
    order_status = as_text(parsed["order_status"])
    if order_status.isna().any():
        raise ValueError("Accepted source orders must have an order status")
    orders = pd.DataFrame({
        "order_id": order_ids,
        "customer_unique_id": as_text(parsed["customer_unique_id"]),
        "source_customer_id": as_text(parsed["customer_id"]),
        "customer_state": as_text(parsed["customer_state"]),
        "order_status": order_status,
        "purchase_ts": parsed["purchase_timestamp"],
        "purchase_date": date_values(parsed["purchase_timestamp"]),
        "approval_ts": parsed["approval_timestamp"],
        "carrier_handoff_ts": parsed["carrier_timestamp"],
        "delivered_ts": parsed["delivery_timestamp"],
        "estimated_delivery_date": date_values(parsed["estimated_delivery_timestamp"]),
        "item_coverage_suitable": parsed["item_coverage_suitable"],
        "unattributed_item_exclusions_exist": parsed["unattributed_item_exclusions_exist"],
    })
    purchase_dates = orders["purchase_date"].dropna()
    calendar = pd.DataFrame({
        "calendar_date": pd.date_range(purchase_dates.min(), purchase_dates.max()).date
        if not purchase_dates.empty else pd.Series(dtype="object")
    })
    customers = (
        as_text(references["customers"]["customer_unique_id"])
        .dropna()
        .drop_duplicates()
        .reset_index(drop=True)
        .to_frame()
    )
    products = (
        references["products"][["product_id", "product_category_name"]]
        .merge(
            references["translations"][["product_category_name", "product_category_name_english"]],
            on="product_category_name",
            how="left",
            validate="many_to_one",
        )
        .rename(columns={
            "product_category_name": "category_name",
            "product_category_name_english": "category_name_en",
        })
    )
    products["category_name"] = as_text(products["category_name"])
    products["category_name_en"] = as_text(products["category_name_en"])
    products, product_placeholders = extend_item_dimension(products, item_source, "product_id")
    sellers = references["sellers"][["seller_id", "seller_state"]].copy()
    sellers["seller_state"] = as_text(sellers["seller_state"])
    sellers, seller_placeholders = extend_item_dimension(sellers, item_source, "seller_id")

    items = item_source[["order_id", "order_item_id", "product_id", "seller_id"]].copy()
    items["order_item_id"] = validated_integer(items["order_item_id"], "Item position")
    raw_amounts = datasets["order_items"].reset_index(drop=True).iloc[item_source["source_row_id"]]
    items["price_brl"] = exact_money(raw_amounts["price"], "Item price").to_numpy()
    items["freight_brl"] = exact_money(raw_amounts["freight_value"], "Item freight").to_numpy()
    payments, payment_audit = payment_records(integrated["payment_result"], order_ids)
    reviews, review_audit = review_records(integrated["review_result"], order_ids)

    return WarehouseSnapshot(
        source_version=source_version,
        tables={
            "dim_date": calendar,
            "dim_customer": customers,
            "dim_product": products,
            "dim_seller": sellers,
            "fact_order": orders,
            "fact_order_item": items,
            "fact_order_payment": payments,
            "fact_order_review": reviews,
        },
        exclusions={
            "item_redundant_rows": len(redundant),
            "item_quarantined_rows": len(quarantined),
            "product_placeholder_rows": product_placeholders,
            "seller_placeholder_rows": seller_placeholders,
            **{
                f"{name}_reference_redundant_rows": len(records)
                for name, records in integrated["reference_redundant"].items()
            },
            **{
                f"timestamp_failed_{record.source_column}": int(record.failed_conversion)
                for record in timestamp_audit.itertuples(index=False)
            },
            **payment_audit,
            **review_audit,
        },
    )
