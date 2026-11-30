"""Regression tests for the decimal marketplace profitability scenario model."""

from dataclasses import replace
from decimal import Decimal
import unittest

from profitability_model import MonthlyObservation, Scenario, aggregate, project


class ProfitabilityModelTests(unittest.TestCase):
    def setUp(self):
        self.month = MonthlyObservation("2018-01", Decimal("100.65"), Decimal("4.85"), 3, 2)
        self.scenario = Scenario(
            "Example", Decimal("0.30"), Decimal("0.10"), Decimal("0.01"),
            Decimal("0.3725"), Decimal("0.335"),
        )

    def test_rounds_each_monthly_line_and_uses_the_settled_refund(self):
        result = project(self.month, self.scenario)

        self.assertEqual(result.modeled_refunded_merchandise_brl, Decimal("10.07"))
        # Commission would round to 27.18 if calculated from the unrounded refund.
        self.assertEqual(result.modeled_commission_revenue_brl, Decimal("27.17"))
        self.assertEqual(result.modeled_processing_cost_brl, Decimal("1.06"))
        self.assertEqual(result.modeled_fulfillment_subsidy_brl, Decimal("0.75"))
        self.assertEqual(result.modeled_support_cost_brl, Decimal("1.01"))
        self.assertEqual(result.modeled_direct_variable_cost_brl, Decimal("2.82"))
        self.assertEqual(result.modeled_contribution_brl, Decimal("24.35"))
        self.assertEqual(result.modeled_contribution_margin_pct, Decimal("89.6209"))

    def test_aggregates_rounded_lines_and_recomputes_the_margin(self):
        scenario = Scenario(
            "Aggregation", Decimal("0.50"), Decimal("0"), Decimal("0"),
            Decimal("0"), Decimal("0.02"),
        )
        months = (
            MonthlyObservation("2018-01", Decimal("0.01"), Decimal("0"), 1, 0),
            MonthlyObservation("2018-02", Decimal("0.07"), Decimal("0"), 1, 0),
        )

        result = aggregate(project(month, scenario) for month in months)

        self.assertEqual(result.modeled_commission_revenue_brl, Decimal("0.05"))
        self.assertEqual(result.modeled_support_cost_brl, Decimal("0.04"))
        self.assertEqual(result.modeled_contribution_brl, Decimal("0.01"))
        self.assertEqual(result.modeled_contribution_margin_pct, Decimal("20.0000"))

    def test_zero_revenue_preserves_the_loss_and_has_no_margin(self):
        result = project(self.month, replace(self.scenario, commission_rate=Decimal("0")))
        self.assertEqual(result.modeled_commission_revenue_brl, Decimal("0.00"))
        self.assertEqual(result.modeled_contribution_brl, Decimal("-2.82"))
        self.assertIsNone(result.modeled_contribution_margin_pct)

        period = aggregate([result])
        self.assertEqual(period.modeled_contribution_brl, Decimal("-2.82"))
        self.assertIsNone(period.modeled_contribution_margin_pct)

    def test_empty_period_has_zero_contribution_and_no_margin(self):
        result = aggregate([])
        self.assertEqual(result.modeled_contribution_brl, Decimal("0.00"))
        self.assertIsNone(result.modeled_contribution_margin_pct)

    def test_rejects_invalid_assumptions(self):
        invalid_fields = (
            ("name", " ", ValueError),
            ("commission_rate", Decimal("1.001"), ValueError),
            ("merchandise_refund_rate", Decimal("-0.01"), ValueError),
            ("processing_rate", 0.01, TypeError),
            ("processing_rate", Decimal("NaN"), ValueError),
            ("fulfillment_subsidy_per_delivered_order_brl", Decimal("-1.00"), ValueError),
            ("support_cost_per_source_order_brl", Decimal("Infinity"), ValueError),
        )
        for field, value, error in invalid_fields:
            with self.subTest(field=field, value=value), self.assertRaises(error):
                project(self.month, replace(self.scenario, **{field: value}))

    def test_rejects_invalid_observations(self):
        invalid_fields = (
            ("purchase_month", "2018-1", ValueError),
            ("purchase_month", "2018-13", ValueError),
            ("merchandise_brl", Decimal("-0.01"), ValueError),
            ("merchandise_brl", Decimal("100.651"), ValueError),
            ("freight_brl", Decimal("4.851"), ValueError),
            ("freight_brl", Decimal("NaN"), ValueError),
            ("source_orders", True, TypeError),
            ("source_orders", -1, ValueError),
            ("delivered_orders", 4, ValueError),
        )
        for field, value, error in invalid_fields:
            with self.subTest(field=field, value=value), self.assertRaises(error):
                project(replace(self.month, **{field: value}), self.scenario)


if __name__ == "__main__":
    unittest.main()
