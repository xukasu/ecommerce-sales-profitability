"""Offline regression tests for customer segmentation and its warehouse input."""

from datetime import date, datetime
from decimal import Decimal
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
import psycopg

from customer_segmentation_data import (
    CustomerActivity,
    PurchaseWindow,
    SegmentationDataError,
    load_cohorts,
)


@unittest.skipUnless(find_spec("sklearn"), "Install the customer segmentation requirements")
class CustomerSegmentationModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from customer_segmentation_model import fit_segmentation

        cls.fit_segmentation = staticmethod(fit_segmentation)
        offsets = np.arange(24)
        cls.features = np.vstack([
            np.column_stack((5 + offsets % 3, np.ones(24), 90 + offsets)),
            np.column_stack((20 + offsets % 4, 3 + offsets % 2, 1500 + 10 * offsets)),
            np.column_stack((140 + offsets, np.ones(24), 90 + offsets)),
        ])
        cls.model = cls.fit_segmentation(cls.features)

    def test_reproduces_assignments_with_canonical_recency_order(self):
        labels = self.model.assign(self.features)
        self.assertEqual(set(labels), set(range(1, self.model.selected_k + 1)))
        self.assertTrue(np.issubdtype(labels.dtype, np.integer))

        recency_by_segment = [
            np.mean(self.features[labels == segment, 0])
            for segment in range(1, self.model.selected_k + 1)
        ]
        self.assertEqual(recency_by_segment, sorted(recency_by_segment))

        shuffled = np.random.default_rng(27).permutation(len(self.features))
        rerun = self.fit_segmentation(self.features[shuffled])
        self.assertEqual(rerun.selected_k, self.model.selected_k)
        np.testing.assert_array_equal(rerun.assign(self.features), labels)

    def test_selected_candidate_has_finite_diagnostics_and_reported_segment_size(self):
        selected = [candidate for candidate in self.model.candidates if candidate.selected]
        self.assertEqual(len(selected), 1)
        candidate = selected[0]
        self.assertEqual(candidate.k, self.model.selected_k)
        self.assertTrue(candidate.meets_minimum_size)
        self.assertTrue(-1 <= candidate.silhouette <= 1)
        self.assertTrue(-1 <= candidate.seed_ari <= 1)

        labels = self.model.assign(self.features)
        smallest_segment = np.bincount(labels)[1:].min()
        self.assertAlmostEqual(candidate.min_cluster_share, smallest_segment / len(labels))

    def test_sparse_purchase_counts_do_not_isolate_a_rare_repeat_customer(self):
        features = np.vstack((
            np.tile([10, 1, 100], (30, 1)),
            np.tile([12, 1, 100], (30, 1)),
            np.tile([110, 1, 100], (60, 1)),
            [10, 2, 100],
        ))
        model = self.fit_segmentation(features)
        labels = model.assign(features)
        self.assertEqual(model.selected_k, 2)
        self.assertEqual(labels[0], labels[-1])
        self.assertNotEqual(labels[0], labels[60])

        selected = next(candidate for candidate in model.candidates if candidate.selected)
        singleton = next(candidate for candidate in model.candidates if candidate.k == 4)
        self.assertGreater(singleton.silhouette, selected.silhouette)
        self.assertAlmostEqual(singleton.min_cluster_share, 1 / len(features))
        self.assertFalse(singleton.meets_minimum_size)

    def test_reports_fallback_when_every_candidate_is_undersized(self):
        features = np.vstack((np.tile([10, 1, 10], (99, 1)), [100, 1, 100]))
        model = self.fit_segmentation(features)
        self.assertEqual(model.selected_k, 2)
        selected = [candidate for candidate in model.candidates if candidate.selected]
        self.assertEqual(len(selected), 1)
        self.assertFalse(selected[0].meets_minimum_size)
        self.assertAlmostEqual(selected[0].min_cluster_share, 0.01)

    def test_scoring_uses_reference_transform_independent_of_the_batch(self):
        scoring = np.array([[7, 1, 100], [22, 4, 1620], [151, 1, 98]])
        outlier = [[350, 12, 900_000]]
        scored_together = self.model.assign(np.vstack((scoring, outlier)))[:len(scoring)]
        np.testing.assert_array_equal(scored_together, self.model.assign(scoring))
        self.assertEqual(self.model.assign(np.empty((0, 3))).size, 0)

    def test_rejects_invalid_feature_rows(self):
        invalid = (
            ([1, 1, 10], "one-dimensional"),
            ([[1, 10]], "missing feature"),
            ([[np.nan, 1, 10]], "missing recency"),
            ([[1, 1, np.inf]], "infinite merchandise"),
            ([[-1, 1, 10]], "negative recency"),
            ([[1, 0, 10]], "zero purchases"),
            ([[1, 1.5, 10]], "fractional purchases"),
            ([[1, 1, -10]], "negative merchandise"),
        )
        for features, reason in invalid:
            with self.subTest(reason=reason):
                with self.assertRaises(ValueError):
                    self.fit_segmentation(np.array(features))
                with self.assertRaises(ValueError):
                    self.model.assign(np.array(features))

    def test_rejects_too_few_rows_or_distinct_observations(self):
        for features in (self.features[:2], np.tile([4, 1, 20], (24, 1))):
            with self.subTest(features=features.shape), self.assertRaises(ValueError):
                self.fit_segmentation(features)


class CustomerSegmentationDataTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.connection_file = Path(directory.name) / "connection.json"
        self.config = {
            "host": "127.0.0.1",
            "port": "5432",
            "dbname": "fixture_warehouse",
            "user": "fixture_reader",
            "passfile": str(Path(directory.name) / "fixture.pgpass"),
        }
        self.connection_file.write_text(json.dumps(self.config), encoding="utf-8")
        self.windows = (
            PurchaseWindow(date(2017, 4, 1), date(2018, 4, 1)),
            PurchaseWindow(date(2017, 9, 1), date(2018, 9, 1)),
        )

    def test_windows_require_ordered_dates(self):
        start = date(2018, 9, 1)
        for end in (start, date(2018, 8, 31), datetime(2018, 9, 2), "2018-09-02"):
            with self.subTest(end=end), self.assertRaises(ValueError):
                PurchaseWindow(start, end)

    @patch("customer_segmentation_data.psycopg.connect")
    def test_uses_one_read_only_snapshot_and_keeps_missing_merchandise(self, connect):
        connection = connect.return_value.__enter__.return_value
        rows = (
            [("durable-a", 1, 2, Decimal("15.05")), ("durable-b", 365, 1, None)],
            [("durable-a", 152, 1, Decimal("0.00"))],
        )

        def execute(query, parameters):
            self.assertIs(connection.read_only, True)
            self.assertEqual(connection.isolation_level, psycopg.IsolationLevel.REPEATABLE_READ)
            index = connection.execute.call_count - 1
            self.assertLess(index, len(self.windows))
            window = self.windows[index]
            self.assertEqual(parameters, (window.end, window.start, window.end))
            self.assertEqual(query.count("%s"), len(parameters))
            sql = " ".join(query.lower().split())
            self.assertIn("from analytics.fct_order_performance", sql)
            self.assertIn("order_status = 'delivered'", sql)
            self.assertIn("customer_unique_id is not null", sql)
            self.assertRegex(sql, r"\bpurchase_date\s*>=\s*%s\b")
            self.assertRegex(sql, r"\bpurchase_date\s*<\s*%s\b")
            self.assertIn("count(*) as purchase_count", sql)
            self.assertIn("bool_and(item_coverage_complete is true and merchandise_brl is not null)", sql)
            self.assertIn("then sum(merchandise_brl)", sql)
            self.assertIn("group by customer_unique_id", sql)
            return Mock(**{"fetchall.return_value": rows[index]})

        connection.execute.side_effect = execute
        self.assertEqual(load_cohorts(self.connection_file, self.windows), [
            [CustomerActivity("durable-a", 1, 2, Decimal("15.05")),
             CustomerActivity("durable-b", 365, 1, None)],
            [CustomerActivity("durable-a", 152, 1, Decimal("0.00"))],
        ])
        connect.assert_called_once()
        self.assertEqual(connect.call_args.kwargs["port"], 5432)
        self.assertIs(connect.call_args.kwargs["autocommit"], False)
        connect.return_value.__enter__.assert_called_once()
        connect.return_value.__exit__.assert_called_once()
        self.assertEqual(connection.execute.call_count, 2)

    @patch("customer_segmentation_data.psycopg.connect")
    def test_rejects_bad_connection_settings_before_trying_to_connect(self, connect):
        self.config["port"] = False
        self.connection_file.write_text(json.dumps(self.config), encoding="utf-8")
        with self.assertRaises(SegmentationDataError):
            load_cohorts(self.connection_file, self.windows)
        connect.assert_not_called()

    @patch("customer_segmentation_data.psycopg.connect")
    def test_warehouse_errors_do_not_expose_connection_details(self, connect):
        connect.side_effect = psycopg.OperationalError("unavailable at fixture-warehouse-host")
        with self.assertRaises(SegmentationDataError) as failure:
            load_cohorts(self.connection_file, self.windows)
        self.assertNotIn("fixture-warehouse-host", str(failure.exception))
        self.assertTrue(failure.exception.__suppress_context__)


if __name__ == "__main__":
    unittest.main()
