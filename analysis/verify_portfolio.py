"""Verify the published Olist portfolio evidence from the repository files."""

import csv
from datetime import date, timedelta
from decimal import Decimal, ROUND_HALF_UP
import json
from math import isclose
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TWO_PLACES = Decimal("0.01")
DEMO_MONTH = "2017-11"


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def round_two_places(value: str | Decimal) -> Decimal:
    return Decimal(value).quantize(TWO_PLACES, rounding=ROUND_HALF_UP)


def verify_warehouse(root: Path) -> str:
    warehouse = root / "reports" / "warehouse"
    load = read_json(warehouse / "load_summary.json")
    dbt = read_json(warehouse / "dbt_verification.json")
    checks = read_csv(warehouse / "focused_reconciliation.csv")
    dbt_checks = dbt["focused_reconciliation"]["checks"]
    require(
        (load["batch_id"], load["source_version"]) == (dbt["warehouse_batch_id"], dbt["source_version"]),
        "The warehouse and dbt reports identify different snapshots.",
    )
    require(
        len(checks) == len(dbt_checks) == load["focused_reconciliation"]["passed"]
        == load["focused_reconciliation"]["total"] == dbt["focused_reconciliation"]["passed"] > 0,
        "The focused check totals do not match.",
    )
    dbt_by_metric = {row["metric"]: row for row in dbt_checks}
    require(
        len(dbt_by_metric) == len(checks)
        and {row["metric"] for row in checks} == dbt_by_metric.keys(),
        "The focused metric lists do not match.",
    )
    for row in checks:
        published = dbt_by_metric[row["metric"]]
        require(
            row["matches"].casefold() == "true" and published["matches"] is True
            and Decimal(row["actual"]) == Decimal(published["actual"])
            and Decimal(row["expected"]) == Decimal(published["expected"])
            and abs(Decimal(row["actual"]) - Decimal(row["expected"])) <= Decimal(published["tolerance"]),
            f"The warehouse and dbt evidence disagree for {row['metric']}.",
        )
    require(
        dbt["models_built"] == dbt["docs_catalogued_models"] == len(dbt["model_rows"])
        and dbt["data_tests_passed"] > 0,
        "The dbt model and test totals are inconsistent.",
    )
    for warehouse_table, model in (
        ("fact_order", "fct_order_performance"), ("fact_order_item", "fct_order_items")
    ):
        require(
            load["table_counts"][warehouse_table] == dbt["model_rows"][model],
            f"The warehouse and dbt row counts disagree for {model}.",
        )

    commercial = read_csv(root / "reports" / "eda" / "commercial_monthly.csv")
    fulfillment = read_csv(root / "reports" / "eda" / "fulfillment_monthly.csv")
    month_commercial = {row["purchase_month"]: row for row in commercial}
    month_fulfillment = {row["purchase_month"]: row for row in fulfillment}
    require(
        len(month_commercial) == len(commercial) and len(month_fulfillment) == len(fulfillment)
        and month_commercial.keys() == month_fulfillment.keys(),
        "The monthly commercial and fulfillment reports have inconsistent month keys.",
    )
    rollups = {
        "eligible_items": sum(int(row["item_count"]) for row in commercial),
        "recorded_merchandise_brl": sum(round_two_places(row["merchandise_value"]) for row in commercial),
        **{
            metric: sum(int(row[metric]) for row in fulfillment)
            for metric in ("delivered_orders", "punctuality_eligible_orders", "late_orders")
        },
    }
    for metric, value in rollups.items():
        require(value == Decimal(dbt_by_metric[metric]["actual"]), f"The monthly reports do not reconcile for {metric}.")

    demo_fulfillment = month_fulfillment[DEMO_MONTH]
    merchandise = round_two_places(month_commercial[DEMO_MONTH]["merchandise_value"])
    late = int(demo_fulfillment["late_orders"])
    eligible = int(demo_fulfillment["punctuality_eligible_orders"])
    require(0 <= late <= eligible and eligible > 0, "The demo month has inconsistent late-delivery counts.")
    rate = round_two_places(Decimal(late) * 100 / Decimal(eligible))
    return (
        f"Batch {load['batch_id']}, {len(checks)} reconciliation checks, "
        f"{dbt['models_built']} dbt models and {dbt['data_tests_passed']} dbt tests. "
        f"{DEMO_MONTH}: BRL {merchandise:,.2f}, {late:,}/{eligible:,} late ({rate:.2f}%)."
    )


def verify_profitability(root: Path) -> str:
    reports = root / "reports" / "profitability"
    names = ("monthly.csv", "summary.csv", "sensitivity.csv", "findings.md")
    with TemporaryDirectory() as temporary:
        regenerated = Path(temporary)
        result = subprocess.run(
            [sys.executable, "-B", str(root / "analysis" / "profitability_scenario_analyzer.py"),
             "--output-dir", str(regenerated)],
            cwd=root, capture_output=True, text=True, check=False,
        )
        require(result.returncode == 0, f"The profitability rebuild failed. {result.stderr.strip()}")
        for name in names:
            require(
                (reports / name).read_text(encoding="utf-8-sig")
                == (regenerated / name).read_text(encoding="utf-8-sig"),
                f"The rebuilt profitability report differs from {name}.",
            )
    return f"All {len(names)} scenario reports reproduced."


def verify_segmentation(root: Path) -> str:
    reports = root / "reports" / "segmentation"
    validation = read_json(reports / "validation.json")
    profiles = read_csv(reports / "profiles.csv")
    transitions = read_csv(reports / "transitions.csv")
    candidates = read_csv(reports / "model_selection.csv")
    groups = set(range(1, validation["selected_clusters"] + 1))
    selected = [int(row["k"]) for row in candidates if row["selected"].casefold() == "true"]
    require(selected == [len(groups)], "The selected cluster count does not match the model comparison.")
    for cohort in ("reference", "latest"):
        values = [row for row in profiles if row["cohort"] == cohort]
        require(
            len(values) == len(groups) and {int(row["segment_id"]) for row in values} == groups
            and all(
                row[key] == validation[cohort][key]
                for row in values for key in ("window_start", "window_end_exclusive")
            )
            and sum(int(row["customers"]) for row in values) == validation[cohort]["scored_customers"],
            f"The published segment profiles do not reconcile for the {cohort} cohort.",
        )
    pairs = {(int(row["reference_segment"]), int(row["latest_segment"])): int(row["customers"]) for row in transitions}
    require(
        len(pairs) == len(transitions) and pairs.keys() == {(left, right) for left in groups for right in groups},
        "The segmentation transition matrix is incomplete.",
    )
    overlap = validation["across_windows"]
    require(
        sum(pairs.values()) == overlap["shared_scored_customers"]
        and sum(pairs[segment, segment] for segment in groups) == overlap["same_segment_customers"],
        "The transition matrix and validation counts do not match.",
    )
    return f"{validation['latest']['scored_customers']:,} latest-window customers across {len(groups)} segments."


def verify_repeat_purchase(root: Path) -> str:
    reports = root / "reports" / "repeat-purchase"
    validation = read_json(reports / "validation.json")
    cohorts = read_csv(reports / "cohorts.csv")
    expected = {row["cohort"]: row for row in validation["cohorts"]}
    require(
        len(cohorts) == 2 and {row["cohort"] for row in cohorts} == expected.keys() == {"train", "test"},
        "The repeat-purchase reports need one training and one test cohort.",
    )
    for row in cohorts:
        cohort = expected[row["cohort"]]
        require(
            all(str(cohort[field]) == row[field] for field in (
                "customers", "repeat_customers", "first_index_date", "last_index_date", "last_label_date"
            )),
            f"The repeat-purchase cohort reports disagree for {row['cohort']}.",
        )
    train, test = expected["train"], expected["test"]
    require(
        train["customers"] + test["customers"] + sum(validation["exclusions"].values()) == validation["observed_customers"],
        "The repeat-purchase cohort and exclusion counts do not reconcile.",
    )
    require(
        date.fromisoformat(train["last_label_date"]) < date.fromisoformat(test["first_index_date"])
        and date.fromisoformat(test["last_label_date"]) < date.fromisoformat(validation["observation_end_exclusive"])
        and all(
            date.fromisoformat(row["last_index_date"]) + timedelta(days=validation["horizon_days"])
            == date.fromisoformat(row["last_label_date"])
            for row in expected.values()
        ),
        "The repeat-purchase report contains an immature or overlapping outcome window.",
    )
    metrics = read_csv(reports / "metrics.csv")
    evaluation = validation["evaluation"]
    require(len(metrics) == 2 and {row["model"] for row in metrics} == {"baseline", "logistic"},
            "The repeat-purchase model comparison is incomplete.")
    for row in metrics:
        require(
            row.keys() == evaluation[row["model"]].keys()
            and all(isclose(float(value), evaluation[row["model"]][field], rel_tol=1e-12)
                    for field, value in row.items() if field != "model"),
            f"The published metrics disagree for {row['model']}.",
        )
    require(
        isclose(evaluation["baseline"]["average_precision"], test["repeat_customers"] / test["customers"]),
        "The constant-score average precision differs from test prevalence.",
    )
    require(
        isclose(
            evaluation["average_precision_delta"],
            evaluation["logistic"]["average_precision"] - evaluation["baseline"]["average_precision"],
        ),
        "The published average-precision difference disagrees with the model scores.",
    )
    return f"{test['customers']:,} held-out customers and {test['repeat_customers']:,} repeat purchasers."


def main() -> int:
    checks = (
        ("Warehouse and monthly checkpoints", verify_warehouse),
        ("Profitability report reproduction", verify_profitability),
        ("Segmentation profiles and transitions", verify_segmentation),
        ("Repeat-purchase design and metrics", verify_repeat_purchase),
    )
    passed = 0
    for name, verify in checks:
        try:
            details = verify(PROJECT_ROOT)
        except (OSError, ValueError, KeyError, TypeError, ArithmeticError, csv.Error) as error:
            print(f"FAIL {name}. {error}", file=sys.stderr)
        else:
            print(f"PASS {name}. {details}")
            passed += 1
    print(f"{passed}/{len(checks)} portfolio checks passed.")
    return int(passed != len(checks))


if __name__ == "__main__":
    raise SystemExit(main())
