"""Offline tests for as-of repeat-purchase cohorts and model evaluation."""

from dataclasses import replace
from datetime import date, datetime, timedelta
from importlib.util import find_spec
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
import psycopg

from repeat_purchase_data import (
    Example,
    IndexEvent,
    RepeatPurchaseDataError,
    load_index_events,
    split_events,
)


class RepeatPurchaseCohortTests(unittest.TestCase):
    def setUp(self):
        self.dates = dict(
            train_start=date(2018, 1, 1),
            train_end=date(2018, 1, 3),
            test_start=date(2018, 4, 3),
            observation_end=date(2018, 7, 4),
        )

    def test_uses_strict_repeat_dates_and_disjoint_mature_cohorts(self):
        start = self.dates["train_start"]
        holdout = self.dates["test_start"]
        events = [
            IndexEvent("before-training", start - timedelta(days=1), 1, "SP", start),
            IndexEvent("day-0", start, 1, "SP", start),
            IndexEvent("day-1", start, 1, "SP", start + timedelta(days=1)),
            IndexEvent("day-90", start, 1, "SP", start + timedelta(days=90)),
            IndexEvent("day-91", start, 1, "SP", start + timedelta(days=91)),
            IndexEvent("same-day-orders", start, 2, None, start + timedelta(days=1)),
            IndexEvent("last-training", start + timedelta(days=1), 1, None, None),
            IndexEvent("embargo-start", self.dates["train_end"], 1, "SP", None),
            IndexEvent("embargo-end", holdout - timedelta(days=1), 1, "SP", None),
            IndexEvent("first-holdout", holdout, 1, "RJ", holdout + timedelta(days=90)),
            IndexEvent("last-mature", holdout + timedelta(days=1), 1, "SP", None),
            IndexEvent("first-immature", holdout + timedelta(days=2), 1, "SP", None),
        ]

        cohorts = split_events(events, **self.dates)

        self.assertEqual(set(cohorts.train), {
            Example("day-0", start, "SP", False),
            Example("day-1", start, "SP", True),
            Example("day-90", start, "SP", True),
            Example("day-91", start, "SP", False),
            Example("last-training", start + timedelta(days=1), None, False),
        })
        self.assertEqual(set(cohorts.test), {
            Example("first-holdout", holdout, "RJ", True),
            Example("last-mature", holdout + timedelta(days=1), "SP", False),
        })
        self.assertEqual(cohorts.exclusions, {
            "before_training": 1,
            "embargo": 2,
            "ambiguous_first_day": 1,
            "incomplete_followup": 1,
        })
        self.assertEqual(cohorts.observed_customers, len(events))

    def test_rejects_holdout_starting_on_the_last_training_label_day(self):
        self.dates["test_start"] -= timedelta(days=1)
        with self.assertRaises(ValueError):
            split_events([], **self.dates)

    def test_rejects_multiple_index_events_for_one_customer(self):
        events = [
            IndexEvent("same", self.dates["train_start"], 1, "SP", None),
            IndexEvent("same", self.dates["test_start"], 1, "RJ", None),
        ]
        with self.assertRaises(ValueError):
            split_events(events, **self.dates)


class RepeatPurchaseWarehouseTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.connection_file = Path(directory.name) / "connection.json"
        self.config = {
            "host": "fixture-warehouse-host",
            "port": "5432",
            "dbname": "fixture_warehouse",
            "user": "fixture_reader",
            "passfile": str(Path(directory.name) / "fixture.pgpass"),
        }
        self.connection_file.write_text(json.dumps(self.config), encoding="utf-8")
        self.observation_end = date(2018, 6, 1)

    @patch("repeat_purchase_data.psycopg.connect")
    def test_queries_first_observed_order_and_first_strictly_later_day(self, connect):
        fixture = sqlite3.connect(":memory:")
        self.addCleanup(fixture.close)
        fixture.create_collation("C", lambda left, right: (left > right) - (left < right))
        fixture.execute("ATTACH DATABASE ':memory:' AS analytics")
        fixture.execute("""
            CREATE TABLE analytics.fct_order_performance (
                customer_unique_id TEXT, purchase_date TEXT, customer_state TEXT, order_status TEXT
            )
        """)
        fixture.executemany("INSERT INTO analytics.fct_order_performance VALUES (?, ?, ?, ?)", [
            ("early", "2017-01-15", "RJ", "canceled"),
            ("early", "2018-05-01", "SP", "unavailable"),
            ("early", "2018-05-02", "SP", "delivered"),
            ("tied", "2018-05-02", "SP", "delivered"),
            ("tied", "2018-05-02", "RJ", "canceled"),
            ("tied", "2018-05-03", "MG", "delivered"),
            ("at-cutoff", "2018-05-31", None, "shipped"),
            ("at-cutoff", "2018-06-01", "SP", "delivered"),
            ("too-late", "2018-06-01", "SP", "delivered"),
            ("missing-date", None, "RJ", "delivered"),
            (None, "2018-05-01", "SP", "delivered"),
        ])
        connection = connect.return_value.__enter__.return_value

        def execute(query, parameters):
            self.assertIs(connection.read_only, True)
            self.assertEqual(connection.isolation_level, psycopg.IsolationLevel.REPEATABLE_READ)
            self.assertEqual(parameters, (self.observation_end,))
            rows = fixture.execute(
                query.replace("%s", "?"), (self.observation_end.isoformat(),),
            ).fetchall()
            converted = [
                (customer_id, date.fromisoformat(index), count, state,
                 date.fromisoformat(next_date) if next_date is not None else None)
                for customer_id, index, count, state, next_date in rows
            ]
            return Mock(**{"fetchall.return_value": converted})

        connection.execute.side_effect = execute
        events = load_index_events(self.connection_file, self.observation_end)

        self.assertEqual(set(events), {
            IndexEvent("early", date(2017, 1, 15), 1, "RJ", date(2018, 5, 1)),
            IndexEvent("tied", date(2018, 5, 2), 2, None, date(2018, 5, 3)),
            IndexEvent("at-cutoff", date(2018, 5, 31), 1, None, None),
        })
        connect.assert_called_once()
        connection.execute.assert_called_once()
        self.assertEqual(connect.call_args.kwargs["port"], 5432)
        self.assertEqual(connect.call_args.kwargs["passfile"], self.config["passfile"])
        self.assertIs(connect.call_args.kwargs["autocommit"], False)

    @patch("repeat_purchase_data.psycopg.connect")
    def test_rejects_a_timestamp_as_the_observation_cutoff(self, connect):
        with self.assertRaises(ValueError):
            load_index_events(self.connection_file, datetime(2018, 6, 1))
        connect.assert_not_called()

    @patch("repeat_purchase_data.psycopg.connect")
    def test_rejects_bad_settings_before_connecting_and_redacts_warehouse_errors(self, connect):
        for config in ({**self.config, "port": False}, {**self.config, "password": "secret"}):
            with self.subTest(config_keys=sorted(config)):
                self.connection_file.write_text(json.dumps(config), encoding="utf-8")
                with self.assertRaises(RepeatPurchaseDataError):
                    load_index_events(self.connection_file, self.observation_end)
        connect.assert_not_called()

        self.connection_file.write_text(json.dumps(self.config), encoding="utf-8")
        connect.side_effect = psycopg.OperationalError("fixture-warehouse-host with secret")
        with self.assertRaises(RepeatPurchaseDataError) as failure:
            load_index_events(self.connection_file, self.observation_end)
        self.assertNotIn("fixture-warehouse-host", str(failure.exception))
        self.assertNotIn("secret", str(failure.exception))
        self.assertTrue(failure.exception.__suppress_context__)


@unittest.skipUnless(find_spec("sklearn"), "Install the repeat-purchase model requirements")
class RepeatPurchaseModelTests(unittest.TestCase):
    def test_features_use_weekday_cyclic_month_and_first_order_state(self):
        from repeat_purchase_model import _feature_columns

        examples = [
            Example("a", date(2018, 1, 1), "SP", False),
            Example("b", date(2024, 1, 1), "SP", True),
            Example("c", date(2018, 2, 6), None, False),
            Example("d", date(2018, 12, 7), "RJ", False),
        ]
        month, categories = _feature_columns(examples)

        np.testing.assert_array_equal(categories, [[0, "SP"], [0, "SP"], [1, None], [4, "RJ"]])
        self.assertEqual(month.shape, (4, 2))
        np.testing.assert_array_equal(month[0], month[1])
        np.testing.assert_allclose(np.linalg.norm(month, axis=1), 1)
        january_to_february = np.linalg.norm(month[0] - month[2])
        december_to_january = np.linalg.norm(month[3] - month[0])
        self.assertAlmostEqual(january_to_february, december_to_january)

    def test_predictions_are_independent_of_the_scoring_batch_and_its_labels(self):
        from repeat_purchase_model import _predict_probabilities

        train = [
            Example(str(i), date(2018, 1, 1) + timedelta(days=i),
                    "RJ" if i % 2 else "SP", i % 5 == 0)
            for i in range(40)
        ]
        train_labels = np.array([example.repeated for example in train], dtype=int)
        test = [
            Example("a", date(2018, 5, 14), "SP", False),
            Example("b", date(2018, 5, 15), "new state", True),
            Example("c", date(2018, 5, 16), None, False),
        ]
        predictions = _predict_probabilities(train, test, train_labels)
        separately = [_predict_probabilities(train, [row], train_labels)[0] for row in test]
        changed = [
            replace(row, customer_id=f"other-{row.customer_id}", repeated=not row.repeated)
            for row in test
        ]

        self.assertTrue(((0 < predictions) & (predictions < 1)).all())
        np.testing.assert_allclose(predictions, separately, rtol=0, atol=1e-12)
        np.testing.assert_allclose(
            predictions, _predict_probabilities(train, changed, train_labels), rtol=0, atol=1e-12,
        )

    def test_rare_event_metrics_count_ties_at_the_review_boundary_fractionally(self):
        from repeat_purchase_model import _score

        labels = np.zeros(100, dtype=int)
        labels[[0, 10]] = 1
        probabilities = np.full(100, 0.01)
        probabilities[:12] = 0.2
        probabilities[0] = 0.9

        metrics = _score("logistic", labels, probabilities, 10)

        self.assertAlmostEqual(metrics.average_precision, 7 / 12)
        self.assertAlmostEqual(
            metrics.brier_score, (0.1**2 + 0.8**2 + 10 * 0.2**2 + 88 * 0.01**2) / 100,
        )
        self.assertAlmostEqual(metrics.predicted_mean_probability, probabilities.mean())
        self.assertAlmostEqual(metrics.top_decile_precision, 2 / 11)
        self.assertAlmostEqual(metrics.top_decile_recall, 10 / 11)
        self.assertAlmostEqual(metrics.top_decile_lift, 100 / 11)
        reversed_metrics = _score("logistic", labels[::-1], probabilities[::-1], 10)
        self.assertAlmostEqual(reversed_metrics.top_decile_precision, metrics.top_decile_precision)

    def test_evaluation_uses_the_training_rate_and_reproducible_bootstrap(self):
        from repeat_purchase_model import _bootstrap_ap_delta, evaluate_models

        train = [
            Example(f"train-{i}", date(2018, 1, 1) + timedelta(days=i),
                    "RJ" if i % 2 else "SP", i >= 36)
            for i in range(40)
        ]
        test = [
            Example(f"test-{i}", date(2018, 5, 1) + timedelta(days=i // 10),
                    "RJ" if i % 2 else "SP", i >= 98)
            for i in range(100)
        ]

        result = evaluate_models(train, test)
        rerun = evaluate_models(train, test)

        self.assertAlmostEqual(result.baseline.predicted_mean_probability, 0.1)
        self.assertAlmostEqual(result.baseline.average_precision, 0.02)
        self.assertAlmostEqual(result.baseline.brier_score, (2 * 0.9**2 + 98 * 0.1**2) / 100)
        self.assertAlmostEqual(result.baseline.top_decile_precision, 0.02)
        self.assertAlmostEqual(result.baseline.top_decile_recall, 0.1)
        self.assertAlmostEqual(result.baseline.top_decile_lift, 1)
        self.assertEqual(result.review_capacity, 10)
        self.assertAlmostEqual(result.average_precision_delta, result.logistic.average_precision - 0.02)
        self.assertEqual(result.ap_delta_ci_low, rerun.ap_delta_ci_low)
        self.assertEqual(result.ap_delta_ci_high, rerun.ap_delta_ci_high)
        self.assertEqual(result.bootstrap_samples, rerun.bootstrap_samples)
        self.assertLessEqual(result.ap_delta_ci_low, result.ap_delta_ci_high)

        labels = np.array([row.repeated for row in test], dtype=int)
        low, high, accepted = _bootstrap_ap_delta(labels, np.full(len(test), 0.1))
        self.assertAlmostEqual(low, 0)
        self.assertAlmostEqual(high, 0)
        self.assertEqual(accepted, result.bootstrap_samples)
        self.assertTrue(0 < accepted < 300)

    def test_bootstrap_is_invariant_to_reordering_score_and_outcome_pairs(self):
        from repeat_purchase_model import _bootstrap_ap_delta

        labels = np.array([0, 1, 0, 0, 1, 0, 0, 0, 0, 0])
        probabilities = np.array([0.1, 0.2, 0.1, 0.1, 0.3, 0.3, 0.1, 0.1, 0.2, 0.1])
        permutation = np.random.default_rng(3).permutation(len(labels))

        self.assertEqual(
            _bootstrap_ap_delta(labels, probabilities),
            _bootstrap_ap_delta(labels[permutation], probabilities[permutation]),
        )


if __name__ == "__main__":
    unittest.main()
