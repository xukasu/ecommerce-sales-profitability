"""Verify the source-to-warehouse mapping with synthetic Olist extracts."""

from datetime import date, datetime
from decimal import Decimal
import unittest

import pandas as pd

from dataset_integration_analyzer import build_test_datasets
from warehouse_source import prepare_snapshot


SOURCE_VERSION = "synthetic-warehouse-v1"


def source_frames() -> dict[str, pd.DataFrame]:
    datasets = build_test_datasets()
    datasets["order_items"] = datasets["order_items"].drop(columns="source_row_id").assign(
        shipping_limit_date="2018-02-04 12:00:00",
        price=["100.10", "200.20", "300.30", "400.40"],
        freight_value=["10.01", "20.02", "30.03", "40.04"],
    )
    datasets["orders"] = datasets["orders"].assign(
        order_purchase_timestamp=["2018-02-01 09:30:00", "2018-02-03 10:00:00", None, "2018-02-04 06:45:00"],
        order_approved_at=["2018-02-01 10:00:00", None, None, "unparseable"],
        order_delivered_carrier_date=["2018-02-02 11:30:00", None, None, None],
        order_delivered_customer_date=["2018-02-05 12:00:00", "2018-02-02 11:00:00", None, None],
        order_estimated_delivery_date=["2018-02-05 00:00:00", "2018-02-06 00:00:00", None, None],
    )
    datasets["payments"] = datasets["payments"].assign(
        payment_value=["150.01", "180.02", "330.03", "50.04"],
        payment_installments=["2", "0", None, "1.5"],
    )
    return datasets


class WarehouseSourceTests(unittest.TestCase):
    def test_prepares_all_tables_and_preserves_source_amounts(self):
        snapshot = prepare_snapshot(source_frames(), SOURCE_VERSION)
        self.assertEqual(snapshot.source_version, SOURCE_VERSION)
        self.assertEqual({name: len(frame) for name, frame in snapshot.tables.items()}, {
            "dim_date": 4,
            "dim_customer": 3,
            "dim_product": 3,
            "dim_seller": 2,
            "fact_order": 4,
            "fact_order_item": 4,
            "fact_order_payment": 4,
            "fact_order_review": 3,
        })
        tables = snapshot.tables
        self.assertEqual(tables["dim_date"]["calendar_date"].tolist(), [date(2018, 2, day) for day in range(1, 5)])
        self.assertEqual(set(tables["dim_customer"]["customer_unique_id"]), {"U001", "U002", "U003"})
        self.assertEqual(tables["dim_seller"].set_index("seller_id").loc["S002", "seller_state"], "RJ")

        products = tables["dim_product"].set_index("product_id")
        self.assertEqual(products.loc["P001", ["category_name", "category_name_en"]].tolist(), ["livros", "books"])
        self.assertTrue(products.loc["P999", ["category_name", "category_name_en"]].isna().all())
        self.assertEqual(snapshot.exclusions["product_placeholder_rows"], 1)

        orders = tables["fact_order"].set_index("order_id")
        self.assertEqual(orders.loc["A002", ["customer_unique_id", "source_customer_id", "customer_state"]].tolist(),
                         ["U001", "C002", "SP"])
        self.assertEqual(orders.loc["A004", "order_status"], "shipped")
        self.assertTrue(orders.loc["A001", "item_coverage_suitable"])

        items = tables["fact_order_item"].set_index(["order_id", "order_item_id"])
        self.assertEqual(items.loc[("A003", 1), ["product_id", "seller_id"]].tolist(), ["P999", "S002"])
        self.assertEqual(items.loc[("A001", 1), "price_brl"], Decimal("100.10"))
        self.assertEqual(sum(items["price_brl"]), Decimal("1001.00"))
        self.assertEqual(sum(items["freight_brl"]), Decimal("100.10"))

    def test_preserves_reversed_timestamps_and_missing_lifecycle_values(self):
        snapshot = prepare_snapshot(source_frames(), SOURCE_VERSION)
        orders = snapshot.tables["fact_order"].set_index("order_id")
        self.assertEqual(orders.loc["A001", "purchase_ts"], datetime(2018, 2, 1, 9, 30))
        self.assertEqual(orders.loc["A001", "purchase_date"], date(2018, 2, 1))
        self.assertEqual(orders.loc["A001", "carrier_handoff_ts"], datetime(2018, 2, 2, 11, 30))
        self.assertEqual(orders.loc["A001", "estimated_delivery_date"], date(2018, 2, 5))
        self.assertLess(orders.loc["A002", "delivered_ts"], orders.loc["A002", "purchase_ts"])
        self.assertTrue(pd.isna(orders.loc["A002", "approval_ts"]))
        self.assertTrue(orders.loc["A003", ["purchase_ts", "purchase_date"]].isna().all())
        self.assertTrue(pd.isna(orders.loc["A004", "approval_ts"]))
        self.assertEqual(snapshot.exclusions["timestamp_failed_order_approved_at"], 1)

    def test_payment_grain_preserves_exact_amounts_and_optional_installments(self):
        datasets = source_frames()
        datasets["payments"].loc[2, "payment_type"] = " "
        snapshot = prepare_snapshot(datasets, SOURCE_VERSION)
        payments = snapshot.tables["fact_order_payment"].set_index(["order_id", "payment_sequential"])
        self.assertTrue(payments.index.is_unique)
        self.assertEqual(payments.loc[("A001", 1), "payment_type"], "credit_card")
        self.assertEqual(payments.loc[("A001", 1), "payment_installments"], 2)
        self.assertEqual(payments.loc[("A001", 2), "payment_installments"], 0)
        self.assertTrue(payments.loc[("A002", 1), ["payment_type", "payment_installments"]].isna().all())
        self.assertTrue(pd.isna(payments.loc[("A004", 1), "payment_installments"]))
        self.assertEqual(sum(payments["payment_value_brl"]), Decimal("710.10"))
        self.assertEqual(snapshot.exclusions["payment_unavailable_installment_rows"], 2)

    def test_review_counts_score_sums_and_identity_flags(self):
        datasets = source_frames()
        datasets["reviews"].loc[2, "review_id"] = "R001"
        datasets["reviews"] = pd.concat([datasets["reviews"], datasets["reviews"].iloc[[0]]], ignore_index=True)
        snapshot = prepare_snapshot(datasets, SOURCE_VERSION)
        reviews = snapshot.tables["fact_order_review"].set_index("order_id")
        self.assertEqual(reviews.loc["A001"].tolist(), [2, 2, 8, True])
        self.assertEqual(reviews.loc["A002"].tolist(), [1, 1, 1, True])
        self.assertEqual(reviews.loc["A004"].tolist(), [1, 0, 0, False])
        self.assertEqual(snapshot.exclusions["review_unusable_score_rows"], 1)
        self.assertEqual(snapshot.exclusions["review_redundant_rows"], 1)

    def test_rejects_fractional_cents_in_accepted_records(self):
        fields = (("order_items", "price"), ("order_items", "freight_value"), ("payments", "payment_value"))
        for dataset, field in fields:
            with self.subTest(dataset=dataset, field=field):
                datasets = source_frames()
                datasets[dataset].loc[0, field] = "12.001"
                with self.assertRaisesRegex(ValueError, "fractional cent"):
                    prepare_snapshot(datasets, SOURCE_VERSION)

    def test_source_order_is_required_for_eligible_items(self):
        datasets = source_frames()
        datasets["order_items"].loc[0, "order_id"] = "missing-order"
        with self.assertRaisesRegex(ValueError, "eligible order items have no source order"):
            prepare_snapshot(datasets, SOURCE_VERSION)

    def test_counts_unattached_payments_and_reviews_without_creating_facts(self):
        datasets = source_frames()
        datasets["payments"].loc[0, "order_id"] = "missing-order"
        datasets["reviews"].loc[0, "order_id"] = "missing-order"
        snapshot = prepare_snapshot(datasets, SOURCE_VERSION)
        self.assertEqual(len(snapshot.tables["fact_order_payment"]), 3)
        review = snapshot.tables["fact_order_review"].set_index("order_id").loc["A001"]
        self.assertEqual(review[["review_observation_count", "review_score_sum"]].tolist(), [1, 3])
        self.assertEqual(snapshot.exclusions["payment_orphaned_rows"], 1)
        self.assertEqual(snapshot.exclusions["review_orphaned_rows"], 1)


if __name__ == "__main__":
    unittest.main()
