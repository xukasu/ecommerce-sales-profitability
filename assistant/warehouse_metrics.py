from datetime import date
import json
import os
from pathlib import Path
import re


_MONTHS = (
    "January", "February", "March", "April", "May", "June", "July", "August",
    "September", "October", "November", "December",
)
_MONTH_NUMBERS = {
    alias.lower(): number
    for number, name in enumerate(_MONTHS, start=1)
    for alias in (name, name[:3])
}
_MONTH_NUMBERS["sept"] = 9
_MONTH_NAMES = "|".join(sorted(_MONTH_NUMBERS, key=len, reverse=True))
_MONTH_TOKEN = re.compile(
    rf"\b(?:(?P<iso_year>\d{{4}})-(?P<iso_month>\d{{1,2}})(?![\w/-])"
    rf"|(?P<name>{_MONTH_NAMES})\.?\s+(?:of\s+)?(?P<year>\d{{4}})(?![\w/-]))"
)
_MONTH_RANGE = re.compile(
    rf"\b(?:{_MONTH_NAMES})\.?\s*(?:-|and|or|to|/)\s*(?:{_MONTH_NAMES})\b"
)
_FULL_DATE = re.compile(
    rf"\b(?:\d{{4}}[-/]\d{{1,2}}[-/]\d{{1,2}}|\d{{1,2}}/\d{{1,2}}/\d{{4}}"
    rf"|\d{{1,2}}(?:st|nd|rd|th)?\s+(?:{_MONTH_NAMES})\.?\s+\d{{4}})\b"
)
_MERCHANDISE = re.compile(r"\bmerchandise\b")
_LATE_RATE = re.compile(
    r"\blate[-\s]+(?:deliver(?:y|ies|ed)[-\s]+)?(?:rate|percentage|share)\b"
    r"|\b(?:percent(?:age)?|share|fraction)\b[^!?]*\b(?:orders|deliveries)\b[^!?]*\blate\b"
)
_AMOUNT_REQUEST = re.compile(
    r"\b(?:how much|how many|what (?:was|were|amount|value|percent(?:age)?|share|fraction)"
    r"|what did\b[^!?]*\b(?:record|total|report|amount to)|do we know|show(?: me)?|give me|"
    r"tell me|calculate|look up|find|list|return|get)\b"
)
_DATED_REQUEST = re.compile(r"\bwhat (?:is|are)\b|^\s*(?:(?:the|total|monthly|recorded|observed|item|olist)\s+)*(?:merchandise|late[-\s])\b")
_DOCUMENTARY_OR_FILTERED = re.compile(
    r"\b(?:why|how (?:do|does|did|is|was|are|were|to)|what (?:does|do)|which orders|"
    r"defin(?:e|ed|ition|itions)|mean(?:ing|s)?|formula|methodology|qualif(?:y|ies)|"
    r"recommend(?:s|ed|ation|ations)?|management|decision|brief|should|diagnostic|capacity|"
    r"profit(?:s|ability|able)?|margin|revenue|freight|payment|refund|review|p90|duration|"
    r"average item|costs?|compare|comparison|versus|vs|trend|forecast|highest|lowest|"
    r"breakdown|change|growth|seller|category|customer|region|state|subset|only|except|"
    r"exclud(?:e|es|ed|ing)|by (?:day|week|month|quarter|year)|"
    r"(?:delivered|shipped|arrived|fulfilled) (?:in|during|on))\b"
)
_UNSUPPORTED_PERIOD = re.compile(r"\b(?:between|through|until|since|to date|q[1-4]|quarter)\b")
_ASK_FOR_MONTH = "Specify one purchase month, such as November 2017 or 2017-11."
_CONNECTION_ENV = "OLIST_ASSISTANT_CONNECTION_FILE"
_CONNECTION_TEXT_KEYS = ("host", "dbname", "user", "passfile")
_CONNECTION_KEYS = {*_CONNECTION_TEXT_KEYS, "port"}
_CONNECTION_UNAVAILABLE = "The monthly warehouse connection settings are unavailable."
_CONNECTION_INCOMPLETE = "The monthly warehouse connection settings are incomplete."
_QUERIES = {
    "merchandise": """
        SELECT merchandise_brl, eligible_items, represented_orders, source_order_count
        FROM analytics.mart_monthly_commercial
        WHERE month_start = %s
    """,
    "late rate": """
        SELECT late_rate_pct, late_orders, punctuality_eligible_orders, delivered_orders
        FROM analytics.mart_monthly_fulfillment
        WHERE month_start = %s
    """,
}


class WarehouseLookupError(RuntimeError):
    """A supported lookup could not reach or read the warehouse."""


def _purchase_month(question):
    if _MONTH_RANGE.search(question) or _FULL_DATE.search(question) or _UNSUPPORTED_PERIOD.search(question):
        return None

    periods = set()
    for match in _MONTH_TOKEN.finditer(question):
        if match["iso_year"]:
            if len(match["iso_month"]) != 2:
                return None
            year, month = int(match["iso_year"]), int(match["iso_month"])
        else:
            year, month = int(match["year"]), _MONTH_NUMBERS[match["name"]]
        try:
            periods.add(date(year, month, 1))
        except ValueError:
            return None
    return periods.pop() if len(periods) == 1 else None


def _render_merchandise(row):
    source = "(Source analytics.mart_monthly_commercial.)"
    if row is None:
        return f"The warehouse has no commercial row for this purchase month. {source}"

    amount, items, represented, orders = row
    merchandise = (
        "Recorded merchandise is unavailable because there are no eligible items."
        if amount is None else f"Recorded merchandise was BRL {amount:,.2f}."
    )
    return (
        f"{merchandise} Eligible items {items:,}. "
        f"Represented orders {represented:,} out of {orders:,} source orders. {source}"
    )


def _render_late_rate(row):
    source = "(Source analytics.mart_monthly_fulfillment.)"
    if row is None:
        return f"The warehouse has no fulfillment row for this purchase month. {source}"

    percentage, late, eligible, delivered = row
    rate = (
        "The late delivery rate is unavailable because no deliveries had a usable punctuality comparison."
        if percentage is None else f"The late delivery rate was {percentage:.2f}%."
    )
    return (
        f"{rate} Late orders {late:,} out of {eligible:,} eligible deliveries. "
        f"Delivered orders overall {delivered:,}. {source}"
    )


def _connection_settings() -> dict[str, str | int]:
    connection_file = os.environ.get(_CONNECTION_ENV)
    if not connection_file:
        raise WarehouseLookupError(_CONNECTION_UNAVAILABLE)

    try:
        config = json.loads(Path(connection_file).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        raise WarehouseLookupError(_CONNECTION_UNAVAILABLE) from None

    if not isinstance(config, dict) or config.keys() != _CONNECTION_KEYS:
        raise WarehouseLookupError(_CONNECTION_INCOMPLETE)
    for key in _CONNECTION_TEXT_KEYS:
        value = config[key]
        if not isinstance(value, str) or not value.strip() or "\x00" in value:
            raise WarehouseLookupError(_CONNECTION_INCOMPLETE)

    port = config["port"]
    if isinstance(port, str) and re.fullmatch(r"[0-9]{1,5}", port):
        port = int(port)
    if type(port) is not int or not 1 <= port <= 65535:
        raise WarehouseLookupError(_CONNECTION_INCOMPLETE)

    return {**config, "port": port}


def answer_monthly_question(question: str) -> str | None:
    """Answer a supported purchase-month lookup, or hand the question back to document retrieval."""
    question = re.sub(r"[_\u2010-\u2015]", "-", question.casefold())
    if _DOCUMENTARY_OR_FILTERED.search(question):
        return None
    metrics = [
        metric for metric, pattern in (("merchandise", _MERCHANDISE), ("late rate", _LATE_RATE))
        if pattern.search(question)
    ]
    dated_request = _DATED_REQUEST.search(question) and _MONTH_TOKEN.search(question)
    if not metrics or not (_AMOUNT_REQUEST.search(question) or dated_request):
        return None

    month = _purchase_month(question)
    if month is None:
        return _ASK_FOR_MONTH

    try:
        import psycopg
    except ImportError:
        raise WarehouseLookupError("Monthly warehouse lookups require the Psycopg driver.") from None

    connection = _connection_settings()

    results = [f"Purchase month {_MONTHS[month.month - 1]} {month.year} ({month.isoformat()[:7]})."]
    renderers = {"merchandise": _render_merchandise, "late rate": _render_late_rate}
    try:
        with psycopg.connect(
            **connection,
            options="-c statement_timeout=5000",
            connect_timeout=5,
            autocommit=False,
        ) as conn:
            conn.read_only = True
            conn.isolation_level = psycopg.IsolationLevel.REPEATABLE_READ
            for metric in metrics:
                row = conn.execute(_QUERIES[metric], (month,)).fetchone()
                results.append(renderers[metric](row))
    except (psycopg.Error, ValueError):
        raise WarehouseLookupError("The monthly warehouse lookup could not be completed.") from None

    return "\n".join(results)
