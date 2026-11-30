"""Read customer purchase activity from the warehouse for half-open date windows."""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
import json
from pathlib import Path
import re

import psycopg


_CONNECTION_TEXT_KEYS = ("host", "dbname", "user", "passfile")
_CONNECTION_KEYS = {*_CONNECTION_TEXT_KEYS, "port"}
_INVALID_SETTINGS = "The warehouse connection settings are incomplete or invalid."

_CUSTOMER_ACTIVITY_SQL = """
    SELECT
        customer_unique_id,
        %s::date - max(purchase_date) AS recency_days,
        count(*) AS purchase_count,
        CASE
            WHEN bool_and(item_coverage_complete IS TRUE AND merchandise_brl IS NOT NULL)
            THEN sum(merchandise_brl)
        END AS complete_merchandise_brl
    FROM analytics.fct_order_performance
    WHERE order_status = 'delivered'
        AND customer_unique_id IS NOT NULL
        AND purchase_date >= %s
        AND purchase_date < %s
    GROUP BY customer_unique_id
    ORDER BY customer_unique_id COLLATE "C"
"""


class SegmentationDataError(RuntimeError):
    """The warehouse settings or customer activity are unavailable."""


@dataclass(frozen=True)
class PurchaseWindow:
    """An inclusive start and exclusive end for purchase dates."""

    start: date
    end: date

    def __post_init__(self):
        if type(self.start) is not date or type(self.end) is not date or self.start >= self.end:
            raise ValueError("A purchase window needs a start date before its end date.")


@dataclass(frozen=True)
class CustomerActivity:
    """A known customer's delivered purchases in one window."""

    customer_id: str
    recency_days: int
    purchase_count: int
    complete_merchandise_brl: Decimal | None


def _connection_settings(connection_file: Path) -> dict[str, str | int]:
    try:
        config = json.loads(Path(connection_file).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        raise SegmentationDataError("The warehouse connection settings could not be read.") from None

    if not isinstance(config, dict) or config.keys() != _CONNECTION_KEYS:
        raise SegmentationDataError(_INVALID_SETTINGS)
    for key in _CONNECTION_TEXT_KEYS:
        value = config[key]
        if not isinstance(value, str) or not value.strip() or "\x00" in value:
            raise SegmentationDataError(_INVALID_SETTINGS)

    port = config["port"]
    if isinstance(port, str) and re.fullmatch(r"[0-9]{1,5}", port):
        port = int(port)
    if type(port) is not int or not 1 <= port <= 65535:
        raise SegmentationDataError(_INVALID_SETTINGS)
    return {**config, "port": port}


def load_cohorts(
    connection_file: Path, windows: Sequence[PurchaseWindow]
) -> list[list[CustomerActivity]]:
    """Fetch windows in the supplied order from a single read-only snapshot."""
    if not windows:
        return []

    settings = _connection_settings(connection_file)
    cohorts = []
    try:
        with psycopg.connect(
            **settings,
            options="-c statement_timeout=30000",
            connect_timeout=5,
            autocommit=False,
        ) as connection:
            connection.read_only = True
            connection.isolation_level = psycopg.IsolationLevel.REPEATABLE_READ
            for window in windows:
                rows = connection.execute(
                    _CUSTOMER_ACTIVITY_SQL, (window.end, window.start, window.end)
                ).fetchall()
                cohorts.append([CustomerActivity(*row) for row in rows])
    except (psycopg.Error, ValueError):
        raise SegmentationDataError("The warehouse customer activity could not be read.") from None
    return cohorts
