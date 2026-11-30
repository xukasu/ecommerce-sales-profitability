"""Audit and evaluate 90-day repeat purchase on a later Olist customer cohort."""

import argparse
import csv
from dataclasses import asdict, fields
from datetime import date, timedelta
from io import StringIO
import json
import os
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory

from repeat_purchase_data import Example, RepeatPurchaseDataError, load_index_events, split_events
from repeat_purchase_model import Evaluation, ModelMetrics, evaluate_models


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = PROJECT_ROOT / "reports" / "repeat-purchase"
TRAIN_START = date(2017, 4, 1)
TRAIN_END = date(2017, 12, 1)
TEST_START = date(2018, 3, 1)
OBSERVATION_END = date(2018, 9, 1)
HORIZON_DAYS = 90


def _cohort_summary(name: str, rows: tuple[Example, ...], start: date, end: date) -> dict:
    repeats = sum(row.repeated for row in rows)
    first = min((row.index_date for row in rows), default=None)
    last = max((row.index_date for row in rows), default=None)
    return {
        "cohort": name,
        "window_start": start.isoformat(),
        "window_end_exclusive": end.isoformat(),
        "customers": len(rows),
        "repeat_customers": repeats,
        "repeat_rate": repeats / len(rows) if rows else None,
        "first_index_date": first.isoformat() if first else None,
        "last_index_date": last.isoformat() if last else None,
        "last_label_date": (last + timedelta(days=HORIZON_DAYS)).isoformat() if last else None,
        "customers_without_recorded_state": sum(row.state is None for row in rows),
    }


def _csv_text(columns: tuple[str, ...], rows: list[dict]) -> str:
    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def _percentage(value: float | None) -> str:
    return f"{value:.2%}" if value is not None else "Unavailable"


def _findings(validation: dict, cohorts: list[dict], evaluation: Evaluation | None) -> str:
    lines = [
        "# 90-day repeat-purchase evaluation",
        "",
        "The evaluation predicts a later recorded purchase within 90 calendar days of a customer’s "
        "first observed purchase. The cohorts use purchase dates and durable customer IDs from the Olist warehouse.",
        "",
        "| Cohort | Eligible first-purchase dates | Customers | Repeat customers | Repeat rate |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for row in cohorts:
        lines.append(
            f"| {row['cohort'].title()} | {row['first_index_date'] or 'Unavailable'} to "
            f"{row['last_index_date'] or 'unavailable'} | {row['customers']:,} | {row['repeat_customers']:,} | "
            f"{_percentage(row['repeat_rate'])} |"
        )
    lines.extend([
        "",
        f"The source contains **{validation['observed_customers']:,}** observed customers before "
        f"{OBSERVATION_END.isoformat()} exclusive. The cohort rules excluded customers before the "
        "training start, during the gap between splits, with insufficient follow-up, or with "
        "multiple first-day orders. [Exclusion counts](validation.json)",
        "",
        "Training outcomes mature before the first test purchase date. "
        "The feature set uses purchase weekday, purchase month, and the destination state recorded for the first order.",
        "",
        "## Held-out comparison",
        "",
    ])
    if evaluation is None:
        lines.append("Training and testing require both repeat and non-repeat outcomes in each cohort.")
    else:
        lines.extend([
            "| Model | Average precision | Brier score | Top-decile precision | Top-decile recall | Top-decile lift |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ])
        for name, result in (("Training-rate baseline", evaluation.baseline), ("Logistic regression", evaluation.logistic)):
            lines.append(
                f"| {name} | {result.average_precision:.5f} | {result.brier_score:.6f} | "
                f"{_percentage(result.top_decile_precision)} | {_percentage(result.top_decile_recall)} | "
                f"{result.top_decile_lift:.2f}× |"
            )
        lines.extend([
            "",
            f"The review budget was **{evaluation.review_capacity:,}** customers. "
            "The evaluation assigns expected credit across tied scores at the cutoff.",
            "",
            f"Logistic regression changed average precision by **{evaluation.average_precision_delta * 100:+.3f} "
            "percentage points** compared with the baseline.",
        ])
        low, high = evaluation.ap_delta_ci_low, evaluation.ap_delta_ci_high
        if low is not None and high is not None:
            if low > 0:
                interpretation = "The interval favors logistic regression in this held-out cohort."
            elif high < 0:
                interpretation = "The interval favors the baseline in this held-out cohort."
            else:
                interpretation = "The interval includes zero, so the ranking comparison is inconclusive."
            lines.extend([
                "",
                f"The 95% paired bootstrap interval was **{low * 100:+.3f} to {high * 100:+.3f} percentage points** "
                f"across {evaluation.bootstrap_samples} resamples. {interpretation}",
            ])
    lines.extend([
        "",
        "The outcome measures purchases visible in this extract. First observed purchases and the 90-day observation window "
        "are defined by the recorded data available for Olist.",
        "",
        "[Method and reproduction](README.md) · [Cohorts](cohorts.csv) · [Evaluation metrics](metrics.csv) · "
        "[Validation summary](validation.json)",
        "",
    ])
    return "\n".join(lines)


def _publish(output_dir: Path, outputs: dict[str, str]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".repeat-purchase-", dir=output_dir) as temporary:
        staging = Path(temporary)
        backups = staging / "previous"
        backups.mkdir()
        for name, content in outputs.items():
            (staging / name).write_text(content, encoding="utf-8", newline="\n")
            if (output_dir / name).exists():
                copy2(output_dir / name, backups / name)

        published = []
        try:
            for name in outputs:
                (staging / name).replace(output_dir / name)
                published.append(name)
        except OSError:
            for name in reversed(published):
                if (backups / name).exists():
                    (backups / name).replace(output_dir / name)
                else:
                    (output_dir / name).unlink()
            raise


def build_evaluation(connection_file: Path, output_dir: Path) -> dict:
    events = load_index_events(connection_file, OBSERVATION_END)
    cohorts = split_events(
        events,
        train_start=TRAIN_START,
        train_end=TRAIN_END,
        test_start=TEST_START,
        observation_end=OBSERVATION_END,
        horizon_days=HORIZON_DAYS,
    )
    cohort_rows = [
        _cohort_summary("train", cohorts.train, TRAIN_START, TRAIN_END),
        _cohort_summary("test", cohorts.test, TEST_START, OBSERVATION_END - timedelta(days=HORIZON_DAYS)),
    ]
    ready = all(0 < row["repeat_customers"] < row["customers"] for row in cohort_rows)
    evaluation = evaluate_models(cohorts.train, cohorts.test) if ready else None
    validation = {
        "source": "analytics.fct_order_performance",
        "observation_end_exclusive": OBSERVATION_END.isoformat(),
        "horizon_days": HORIZON_DAYS,
        "train_test_gap_days": (TEST_START - TRAIN_END).days,
        "observed_customers": cohorts.observed_customers,
        "exclusions": cohorts.exclusions,
        "cohorts": cohort_rows,
        "ready_for_evaluation": ready,
        "evaluation": asdict(evaluation) if evaluation is not None else None,
    }
    metrics = [asdict(evaluation.baseline), asdict(evaluation.logistic)] if evaluation is not None else []
    _publish(output_dir, {
        "cohorts.csv": _csv_text(tuple(cohort_rows[0]), cohort_rows),
        "metrics.csv": _csv_text(tuple(field.name for field in fields(ModelMetrics)), metrics),
        "validation.json": json.dumps(validation, indent=2) + "\n",
        "findings.md": _findings(validation, cohort_rows, evaluation),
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
        validation = build_evaluation(args.connection_file, args.output_dir)
    except (RepeatPurchaseDataError, OSError, ValueError) as error:
        parser.exit(1, f"Repeat-purchase evaluation failed: {error}\n")
    for row in validation["cohorts"]:
        print(f"{row['cohort'].title()}: {row['customers']:,} customers and {row['repeat_customers']:,} repeats.")
    if not validation["ready_for_evaluation"]:
        print("Published the readiness audit. Both outcomes are required for modeling in each cohort.")
    print(f"Aggregate reports saved to {args.output_dir.resolve()}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
