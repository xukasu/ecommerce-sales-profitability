"""Calculate hypothetical marketplace contribution from monthly observations."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP


_CENT = Decimal('0.01')
_ZERO_MONEY = Decimal('0.00')
_PCT_QUANTUM = Decimal('0.0001')


def _validate_decimal(name: str, value: Decimal) -> None:
    if not isinstance(value, Decimal):
        raise TypeError(f'{name} must be a Decimal')
    if not value.is_finite() or value < 0:
        raise ValueError(f'{name} must be finite and nonnegative')


@dataclass(frozen=True)
class MonthlyObservation:
    purchase_month: str
    merchandise_brl: Decimal
    freight_brl: Decimal
    source_orders: int
    delivered_orders: int

    def __post_init__(self) -> None:
        if not isinstance(self.purchase_month, str):
            raise TypeError('purchase_month must be a string')
        if (not re.fullmatch(r'[0-9]{4}-(0[1-9]|1[0-2])', self.purchase_month)
                or self.purchase_month.startswith('0000-')):
            raise ValueError('purchase_month must be a valid YYYY-MM')

        for name in ('merchandise_brl', 'freight_brl'):
            amount = getattr(self, name)
            _validate_decimal(name, amount)
            parts = amount.as_tuple()
            subcent_places = -parts.exponent - 2
            if subcent_places > 0 and any(parts.digits[-subcent_places:]):
                raise ValueError(f'{name} must be a whole number of cents')
        for name in ('source_orders', 'delivered_orders'):
            count = getattr(self, name)
            if not isinstance(count, int) or isinstance(count, bool):
                raise TypeError(f'{name} must be an integer')
            if count < 0:
                raise ValueError(f'{name} must be nonnegative')
        if self.delivered_orders > self.source_orders:
            raise ValueError('delivered_orders cannot exceed source_orders')


@dataclass(frozen=True)
class Scenario:
    name: str
    commission_rate: Decimal
    merchandise_refund_rate: Decimal
    processing_rate: Decimal
    fulfillment_subsidy_per_delivered_order_brl: Decimal
    support_cost_per_source_order_brl: Decimal

    def __post_init__(self) -> None:
        if not isinstance(self.name, str):
            raise TypeError('scenario name must be a string')
        if not self.name.strip():
            raise ValueError('scenario name must not be blank')

        for name in ('commission_rate', 'merchandise_refund_rate', 'processing_rate'):
            rate = getattr(self, name)
            _validate_decimal(name, rate)
            if rate > 1:
                raise ValueError(f'{name} must be at most 1')
        for name in (
            'fulfillment_subsidy_per_delivered_order_brl',
            'support_cost_per_source_order_brl',
        ):
            _validate_decimal(name, getattr(self, name))


@dataclass(frozen=True)
class Projection:
    modeled_refunded_merchandise_brl: Decimal
    modeled_commission_revenue_brl: Decimal
    modeled_processing_cost_brl: Decimal
    modeled_fulfillment_subsidy_brl: Decimal
    modeled_support_cost_brl: Decimal
    modeled_contribution_brl: Decimal

    @property
    def modeled_direct_variable_cost_brl(self) -> Decimal:
        return (self.modeled_processing_cost_brl + self.modeled_fulfillment_subsidy_brl
                + self.modeled_support_cost_brl)

    @property
    def modeled_contribution_margin_pct(self) -> Decimal | None:
        if self.modeled_commission_revenue_brl == 0:
            return None
        percentage = 100 * self.modeled_contribution_brl / self.modeled_commission_revenue_brl
        return percentage.quantize(_PCT_QUANTUM, rounding=ROUND_HALF_UP)


def _round_money(amount: Decimal) -> Decimal:
    rounded = amount.quantize(_CENT, rounding=ROUND_HALF_UP)
    return _ZERO_MONEY if rounded.is_zero() else rounded


def _projection(
    refund: Decimal, commission: Decimal, processing: Decimal, subsidy: Decimal, support: Decimal,
) -> Projection:
    return Projection(
        modeled_refunded_merchandise_brl=refund,
        modeled_commission_revenue_brl=commission,
        modeled_processing_cost_brl=processing,
        modeled_fulfillment_subsidy_brl=subsidy,
        modeled_support_cost_brl=support,
        modeled_contribution_brl=commission - (processing + subsidy + support),
    )


def project(month: MonthlyObservation, scenario: Scenario) -> Projection:
    if not isinstance(month, MonthlyObservation):
        raise TypeError('month must be a MonthlyObservation')
    if not isinstance(scenario, Scenario):
        raise TypeError('scenario must be a Scenario')

    refund = _round_money(month.merchandise_brl * scenario.merchandise_refund_rate)
    commission = _round_money((month.merchandise_brl - refund) * scenario.commission_rate)
    # Item-summed gross charges proxy the processing base, with fees retained on refunds.
    processing = _round_money((month.merchandise_brl + month.freight_brl) * scenario.processing_rate)
    subsidy = _round_money(month.delivered_orders * scenario.fulfillment_subsidy_per_delivered_order_brl)
    support = _round_money(month.source_orders * scenario.support_cost_per_source_order_brl)
    return _projection(refund, commission, processing, subsidy, support)


def aggregate(projections: Iterable[Projection]) -> Projection:
    refund = commission = processing = subsidy = support = _ZERO_MONEY
    for projection in projections:
        if not isinstance(projection, Projection):
            raise TypeError('projections must contain Projection objects')
        refund += projection.modeled_refunded_merchandise_brl
        commission += projection.modeled_commission_revenue_brl
        processing += projection.modeled_processing_cost_brl
        subsidy += projection.modeled_fulfillment_subsidy_brl
        support += projection.modeled_support_cost_brl
    return _projection(refund, commission, processing, subsidy, support)
