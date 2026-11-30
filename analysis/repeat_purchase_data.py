"""Read first observed orders and construct fully observed repeat-purchase cohorts."""

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import psycopg

from customer_segmentation_data import SegmentationDataError, _connection_settings


_INDEX_EVENTS_SQL = """
    WITH customer_days AS (
        SELECT
            customer_unique_id,
            purchase_date,
            count(*) AS first_day_orders,
            CASE WHEN count(*) = 1 THEN min(customer_state) END AS customer_state
        FROM analytics.fct_order_performance
        WHERE customer_unique_id IS NOT NULL
            AND purchase_date < %s
        GROUP BY customer_unique_id, purchase_date
    ),
    sequenced_days AS (
        SELECT
            customer_unique_id,
            purchase_date,
            first_day_orders,
            customer_state,
            row_number() OVER customer_dates AS purchase_day_number,
            lead(purchase_date) OVER customer_dates AS next_purchase_date
        FROM customer_days
        WINDOW customer_dates AS (PARTITION BY customer_unique_id ORDER BY purchase_date)
    )
    SELECT customer_unique_id, purchase_date, first_day_orders, customer_state, next_purchase_date
    FROM sequenced_days
    WHERE purchase_day_number = 1
    ORDER BY customer_unique_id COLLATE "C"
"""


class RepeatPurchaseDataError(SegmentationDataError):
    """The warehouse settings or first observed orders are unavailable."""


@dataclass(frozen=True)
class IndexEvent:
    """A customer's first observed order date and next distinct purchase date."""

    customer_id: str
    index_date: date
    first_day_orders: int
    state: str | None
    next_purchase_date: date | None


@dataclass(frozen=True)
class Example:
    """An eligible index order with a fully observed repeat-purchase label."""

    customer_id: str
    index_date: date
    state: str | None
    repeated: bool


@dataclass(frozen=True)
class Cohorts:
    """Disjoint cohorts and the number of observed customers excluded for each reason."""

    train: tuple[Example, ...]
    test: tuple[Example, ...]
    exclusions: dict[str, int]
    observed_customers: int


def load_index_events(connection_file: Path, observation_end: date) -> list[IndexEvent]:
    """Read dated orders for known customers before the exclusive cutoff, across all statuses."""
    if type(observation_end) is not date:
        raise ValueError("The observation cutoff must be a date.")

    try:
        settings = _connection_settings(connection_file)
    except SegmentationDataError as error:
        raise RepeatPurchaseDataError(str(error)) from None

    try:
        with psycopg.connect(
            **settings,
            options="-c statement_timeout=30000",
            connect_timeout=5,
            autocommit=False,
        ) as connection:
            connection.read_only = True
            connection.isolation_level = psycopg.IsolationLevel.REPEATABLE_READ
            rows = connection.execute(_INDEX_EVENTS_SQL, (observation_end,)).fetchall()
    except (psycopg.Error, ValueError):
        raise RepeatPurchaseDataError("The warehouse first observed orders could not be read.") from None
    return [IndexEvent(*row) for row in rows]


def split_events(
    events: Iterable[IndexEvent],
    *,
    train_start: date,
    train_end: date,
    test_start: date,
    observation_end: date,
    horizon_days: int = 90,
) -> Cohorts:
    """Split first observed orders and count each excluded customer once."""
    dates = (train_start, train_end, test_start, observation_end)
    if any(type(day) is not date for day in dates) or not (
        train_start < train_end <= test_start < observation_end
    ):
        raise ValueError("Training and test windows must be ordered, nonempty date ranges.")
    if type(horizon_days) is not int or horizon_days < 1:
        raise ValueError("The repeat-purchase horizon must be a positive number of days.")
    if (test_start - train_end).days < horizon_days:
        raise ValueError("The last possible training outcome must precede the test start.")

    train = []
    test = []
    exclusions = {
        "before_training": 0,
        "embargo": 0,
        "incomplete_followup": 0,
        "ambiguous_first_day": 0,
    }
    observed_ids = set()
    for event in events:
        if event.customer_id in observed_ids:
            raise ValueError("Expected one first observed event per customer.")
        observed_ids.add(event.customer_id)

        if event.index_date < train_start:
            exclusions["before_training"] += 1
        elif train_end <= event.index_date < test_start:
            exclusions["embargo"] += 1
        elif (observation_end - event.index_date).days <= horizon_days:
            exclusions["incomplete_followup"] += 1
        elif event.first_day_orders != 1:
            exclusions["ambiguous_first_day"] += 1
        else:
            repeated = event.next_purchase_date is not None and (
                1 <= (event.next_purchase_date - event.index_date).days <= horizon_days
            )
            example = Example(event.customer_id, event.index_date, event.state, repeated)
            cohort = train if event.index_date < train_end else test
            cohort.append(example)

    return Cohorts(tuple(train), tuple(test), exclusions, len(observed_ids))
