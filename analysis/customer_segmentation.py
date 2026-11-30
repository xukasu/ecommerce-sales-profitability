"""Fit retrospective Olist customer segments and compare two purchase windows."""

import argparse
from collections import Counter
from contextlib import ExitStack
import csv
from dataclasses import asdict
from datetime import date
from decimal import Decimal, ROUND_HALF_UP
from io import StringIO
import json
import os
from pathlib import Path
from shutil import copy2
from statistics import median
from tempfile import TemporaryDirectory

import numpy as np
from sklearn.metrics import adjusted_rand_score

from customer_segmentation_data import (
    CustomerActivity,
    PurchaseWindow,
    SegmentationDataError,
    load_cohorts,
)
from customer_segmentation_model import fit_segmentation


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = PROJECT_ROOT / "reports" / "segmentation"
ASSIGNMENTS_FILE = PROJECT_ROOT / "data" / "processed" / "segmentation" / "customer_segments.csv"
REFERENCE = PurchaseWindow(date(2017, 4, 1), date(2018, 4, 1))
LATEST = PurchaseWindow(date(2017, 9, 1), date(2018, 9, 1))
TWO_PLACES = Decimal("0.01")


def _scorable(cohort: list[CustomerActivity]) -> tuple[list[CustomerActivity], np.ndarray]:
    rows = [customer for customer in cohort if customer.complete_merchandise_brl is not None]
    if not rows:
        raise ValueError("A purchase window has no customers with complete merchandise coverage.")
    features = np.asarray(
        [
            (customer.recency_days, customer.purchase_count, float(customer.complete_merchandise_brl))
            for customer in rows
        ],
        dtype=float,
    )
    return rows, features


def _decimal_display(value: Decimal | float | int) -> str:
    return str(Decimal(str(value)).quantize(TWO_PLACES, rounding=ROUND_HALF_UP))


def _percentage(numerator: Decimal | int, denominator: Decimal | int) -> str | None:
    if denominator == 0:
        return None
    return _decimal_display(Decimal(numerator) * 100 / Decimal(denominator))


def _profiles(
    cohort: str,
    window: PurchaseWindow,
    customers: list[CustomerActivity],
    labels: np.ndarray,
    clusters: int,
) -> list[dict]:
    grouped: dict[int, list[CustomerActivity]] = {segment: [] for segment in range(1, clusters + 1)}
    for customer, segment in zip(customers, labels, strict=True):
        grouped[int(segment)].append(customer)
    total_merchandise = sum(
        (customer.complete_merchandise_brl for customer in customers), Decimal("0.00")
    )

    profiles = []
    for segment, members in grouped.items():
        merchandise = [customer.complete_merchandise_brl for customer in members]
        profiles.append({
            "cohort": cohort,
            "window_start": window.start.isoformat(),
            "window_end_exclusive": window.end.isoformat(),
            "segment_id": segment,
            "customers": len(members),
            "customer_share_pct": _percentage(len(members), len(customers)),
            "median_recency_days": _decimal_display(median(customer.recency_days for customer in members)) if members else None,
            "median_purchase_count": _decimal_display(median(customer.purchase_count for customer in members)) if members else None,
            "repeat_customer_pct": _percentage(sum(customer.purchase_count >= 2 for customer in members), len(members)),
            "median_merchandise_brl": _decimal_display(median(merchandise)) if members else None,
            "merchandise_share_pct": _percentage(sum(merchandise, Decimal("0.00")), total_merchandise),
        })
    return profiles


def _stability(
    reference: dict[str, int], latest: dict[str, int], clusters: int
) -> tuple[dict, list[dict]]:
    common = sorted(reference.keys() & latest.keys())
    early_labels = [reference[customer] for customer in common]
    later_labels = [latest[customer] for customer in common]
    pairs = Counter(zip(early_labels, later_labels, strict=True))
    source_totals = Counter(early_labels)
    latest_totals = Counter(later_labels)
    unchanged = sum(pairs[segment, segment] for segment in range(1, clusters + 1))
    metrics = {
        "shared_scored_customers": len(common),
        "reference_only_scored_customers": len(reference) - len(common),
        "latest_only_scored_customers": len(latest) - len(common),
        "same_segment_customers": unchanged,
        "same_segment_pct": _percentage(unchanged, len(common)),
        "expected_agreement_pct_from_segment_shares": _percentage(
            sum(source_totals[segment] * latest_totals[segment] for segment in range(1, clusters + 1)),
            len(common) ** 2,
        ),
        "adjusted_rand_index": round(float(adjusted_rand_score(early_labels, later_labels)), 6)
        if len(common) >= 2 else None,
    }
    transitions = [
        {
            "reference_segment": source,
            "latest_segment": target,
            "customers": pairs[source, target],
            "share_of_shared_reference_segment_pct": _percentage(pairs[source, target], source_totals[source]),
        }
        for source in range(1, clusters + 1)
        for target in range(1, clusters + 1)
    ]
    return metrics, transitions


def _cohort_summary(window: PurchaseWindow, total: int, customers: list[CustomerActivity]) -> dict:
    return {
        "window_start": window.start.isoformat(),
        "window_end_exclusive": window.end.isoformat(),
        "customers_with_delivered_purchases": total,
        "scored_customers": len(customers),
        "customers_excluded_for_incomplete_merchandise": total - len(customers),
        "repeat_customer_pct_of_scored": _percentage(
            sum(customer.purchase_count >= 2 for customer in customers), len(customers)
        ),
    }


def _csv_text(rows: list[dict]) -> str:
    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def _pct_display(percentage: str | None) -> str:
    return f"{percentage}%" if percentage is not None else "Unavailable"


def _findings(validation: dict, profiles: list[dict], candidates: list[dict]) -> str:
    reference, latest = validation["reference"], validation["latest"]
    stability = validation["across_windows"]
    selected = next(candidate for candidate in candidates if candidate["selected"])
    latest_profiles = [profile for profile in profiles if profile["cohort"] == "latest"]
    occupied = [profile for profile in latest_profiles if profile["customers"]]
    recent = min(occupied, key=lambda profile: Decimal(profile["median_recency_days"]))
    highest_spend = max(occupied, key=lambda profile: Decimal(profile["median_merchandise_brl"]))
    ari = stability["adjusted_rand_index"]
    ari_text = f"{ari:.3f}" if ari is not None else "unavailable"
    lines = [
        "# Customer segmentation findings",
        "",
        f"The reference model selected **{selected['k']} segments**. Its sampled silhouette was "
        f"**{selected['silhouette']:.3f}**. Refitting with the alternate seed produced an adjusted Rand "
        f"index of **{selected['seed_ari']:.3f}** on the reference customers.",
        "",
        "| Purchase window | Scored customers | Excluded for incomplete merchandise | Repeat share of scored customers |",
        "| --- | ---: | ---: | ---: |",
    ]
    if not selected["meets_minimum_size"]:
        lines[4:4] = [
            "The highest-scoring model was used because every candidate had a reference segment below 5%.",
            "",
        ]
    for name, row in (("Reference", reference), ("Latest", latest)):
        lines.append(
            f"| {name}, {row['window_start']} to {row['window_end_exclusive']} exclusive | "
            f"{row['scored_customers']:,} | {row['customers_excluded_for_incomplete_merchandise']:,} | "
            f"{_pct_display(row['repeat_customer_pct_of_scored'])} |"
        )
    lines.extend([
        "",
        "## Latest segment profiles",
        "",
        "| Segment | Customers | Share | Median recency (days) | Median merchandise (BRL) | Repeat share |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for profile in latest_profiles:
        lines.append(
            f"| {profile['segment_id']} | {profile['customers']:,} | "
            f"{_pct_display(profile['customer_share_pct'])} | {profile['median_recency_days'] or 'Unavailable'} | "
            f"{profile['median_merchandise_brl'] or 'Unavailable'} | "
            f"{_pct_display(profile['repeat_customer_pct'])} |"
        )
    lines.extend([
        "",
        "## Movement across windows",
        "",
        f"Of **{stability['shared_scored_customers']:,}** customers scored in both windows, "
        f"**{stability['same_segment_customers']:,}** kept the same assignment "
        f"(**{_pct_display(stability['same_segment_pct'])}**). The adjusted Rand index was "
        f"**{ari_text}**. Expected agreement from the two windows’ segment shares was "
        f"**{_pct_display(stability['expected_agreement_pct_from_segment_shares'])}**. "
        "These figures describe assignment movement as purchases enter or leave "
        "the windows and recency changes. Use the transition table to see which movements were most common.",
        "",
        "## Management interpretation",
        "",
        f"Segment {recent['segment_id']} has the most recent median purchase in the latest window, "
        f"and segment {highest_spend['segment_id']} has the highest median recorded merchandise. "
        + (
            "The chance-adjusted comparison shows little evidence of persistent groups between these windows. "
            if ari is not None and ari <= 0 else ""
        )
        + "These profiles provide starting groups for testing engagement approaches. "
        "Refresh assignments before each test and compare outcomes with a control group. "
        "The historical extract uses final recorded order statuses and item coverage for both windows.",
        "",
        "[Method and reproduction](README.md) · [Profiles](profiles.csv) · [Model selection](model_selection.csv) · "
        "[Transitions](transitions.csv) · [Validation summary](validation.json)",
        "",
    ])
    return "\n".join(lines)


def _publish(outputs: dict[Path, str]) -> None:
    with ExitStack() as stack:
        staging = {}
        for parent in dict.fromkeys(path.parent for path in outputs):
            parent.mkdir(parents=True, exist_ok=True)
            directory = Path(stack.enter_context(TemporaryDirectory(prefix=".segmentation-", dir=parent)))
            (directory / "previous").mkdir()
            staging[parent] = directory
        for path, content in outputs.items():
            directory = staging[path.parent]
            (directory / path.name).write_text(content, encoding="utf-8", newline="\n")
            if path.exists():
                copy2(path, directory / "previous" / path.name)

        published = []
        try:
            for path in outputs:
                (staging[path.parent] / path.name).replace(path)
                published.append(path)
        except OSError:
            for path in reversed(published):
                backup = staging[path.parent] / "previous" / path.name
                if backup.exists():
                    backup.replace(path)
                else:
                    path.unlink()
            raise


def build_segmentation(connection_file: Path, output_dir: Path) -> dict:
    reference_cohort, latest_cohort = load_cohorts(connection_file, (REFERENCE, LATEST))
    reference, reference_features = _scorable(reference_cohort)
    latest, latest_features = _scorable(latest_cohort)
    model = fit_segmentation(reference_features)
    reference_labels = model.assign(reference_features)
    latest_labels = model.assign(latest_features)
    clusters = model.selected_k

    profiles = _profiles("reference", REFERENCE, reference, reference_labels, clusters)
    profiles.extend(_profiles("latest", LATEST, latest, latest_labels, clusters))
    reference_by_id = {customer.customer_id: int(label) for customer, label in zip(reference, reference_labels, strict=True)}
    latest_by_id = {customer.customer_id: int(label) for customer, label in zip(latest, latest_labels, strict=True)}
    stability, transitions = _stability(reference_by_id, latest_by_id, clusters)
    validation = {
        "source": "analytics.fct_order_performance",
        "selected_clusters": clusters,
        "reference": _cohort_summary(REFERENCE, len(reference_cohort), reference),
        "latest": _cohort_summary(LATEST, len(latest_cohort), latest),
        "across_windows": stability,
    }
    candidates = [asdict(candidate) for candidate in model.candidates]
    assignments = [
        {
            "customer_unique_id": customer.customer_id,
            "window_start": LATEST.start.isoformat(),
            "window_end_exclusive": LATEST.end.isoformat(),
            "segment_id": latest_by_id[customer.customer_id],
        }
        for customer in latest
    ]
    _publish({
        output_dir / "profiles.csv": _csv_text(profiles),
        output_dir / "model_selection.csv": _csv_text(candidates),
        output_dir / "transitions.csv": _csv_text(transitions),
        output_dir / "validation.json": json.dumps(validation, indent=2) + "\n",
        output_dir / "findings.md": _findings(validation, profiles, candidates),
        ASSIGNMENTS_FILE: _csv_text(assignments),
    })
    return validation


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--connection-file", type=Path, default=os.environ.get("OLIST_ASSISTANT_CONNECTION_FILE"))
    parser.add_argument("--output-dir", type=Path, default=REPORT_DIR)
    args = parser.parse_args(argv)
    if args.connection_file is None:
        parser.error("Set OLIST_ASSISTANT_CONNECTION_FILE or pass --connection-file.")
    try:
        validation = build_segmentation(args.connection_file, args.output_dir)
    except (SegmentationDataError, OSError, ValueError) as error:
        parser.exit(1, f"Customer segmentation failed: {error}\n")
    print(
        f"Published {validation['selected_clusters']} segments for "
        f"{validation['latest']['scored_customers']:,} latest-window customers."
    )
    print(f"Aggregate reports saved to {args.output_dir.resolve()}.")
    print(f"Local assignments saved to {ASSIGNMENTS_FILE}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
