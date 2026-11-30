"""Build marketplace contribution scenarios from published Olist monthly figures."""

import argparse
import csv
from dataclasses import asdict, fields, replace
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
import json
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory

from profitability_model import MonthlyObservation, Projection, Scenario, aggregate, project


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_DIR = PROJECT_ROOT / "reports" / "eda"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "reports" / "profitability"
SCENARIO_ORDER = ("adverse", "baseline", "favorable")
CENT = Decimal("0.01")
EXPORT_NOISE_TOLERANCE = Decimal("0.00000001")
DRIVER_LABELS = {
    "commission_rate": "Commission rate",
    "merchandise_refund_rate": "Merchandise refund rate",
    "processing_rate": "Payment processing rate",
    "fulfillment_subsidy_per_delivered_order_brl": "Subsidy per delivered order",
    "support_cost_per_source_order_brl": "Support cost per source order",
}


def _monthly_rows(path: Path, required: set[str]) -> dict[str, dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if not required.issubset(reader.fieldnames or ()):
            missing = ", ".join(sorted(required.difference(reader.fieldnames or ())))
            raise ValueError(f"{path.name} is missing required columns: {missing}.")

        rows = {}
        for line, row in enumerate(reader, start=2):
            month = (row["purchase_month"] or "").strip()
            if not month or month in rows:
                raise ValueError(f"{path.name} has a blank or duplicate purchase month at row {line}.")
            rows[month] = row
        if not rows:
            raise ValueError(f"{path.name} contains no purchase months.")
    return rows


def _observed_brl(value: str) -> Decimal:
    amount = Decimal(value)
    if not amount.is_finite() or amount < 0:
        raise ValueError("Observed amounts must be finite and nonnegative.")
    cents = amount.quantize(CENT, rounding=ROUND_HALF_UP)
    if abs(amount - cents) > EXPORT_NOISE_TOLERANCE:
        raise ValueError("Observed amounts must have cent precision.")
    return cents


def load_observations(input_dir: Path) -> list[MonthlyObservation]:
    """Join the published commercial and fulfillment extracts by purchase month."""
    commercial = _monthly_rows(
        input_dir / "commercial_monthly.csv",
        {"purchase_month", "merchandise_value", "freight_charges", "source_order_count"},
    )
    fulfillment = _monthly_rows(
        input_dir / "fulfillment_monthly.csv", {"purchase_month", "delivered_orders"}
    )
    if commercial.keys() != fulfillment.keys():
        raise ValueError("The commercial and fulfillment extracts must contain the same purchase months.")

    observations = []
    for month, row in sorted(commercial.items()):
        try:
            observations.append(
                MonthlyObservation(
                    purchase_month=month,
                    merchandise_brl=_observed_brl(row["merchandise_value"]),
                    freight_brl=_observed_brl(row["freight_charges"]),
                    source_orders=int(row["source_order_count"]),
                    delivered_orders=int(fulfillment[month]["delivered_orders"]),
                )
            )
        except (InvalidOperation, TypeError, ValueError) as error:
            raise ValueError(f"Invalid observation for {month}: {error}") from None
    return observations


def load_scenarios(path: Path) -> dict[str, Scenario]:
    """Read and validate the illustrative assumptions without binary floats."""
    inputs = json.loads(path.read_text(encoding="utf-8-sig"), parse_float=Decimal)
    if not isinstance(inputs, dict) or inputs.keys() != set(SCENARIO_ORDER):
        raise ValueError("The assumptions file must define adverse, baseline, and favorable scenarios.")
    assumption_fields = {field.name for field in fields(Scenario)} - {"name"}

    scenarios = {}
    for name in SCENARIO_ORDER:
        values = inputs[name]
        if not isinstance(values, dict) or values.keys() != assumption_fields:
            raise ValueError(f"Scenario {name} must define exactly the assumptions listed in the model guide.")
        try:
            rates = {field: Decimal(str(value)) for field, value in values.items()}
            scenarios[name] = Scenario(name=name, **rates)
        except (InvalidOperation, TypeError, ValueError) as error:
            raise ValueError(f"Invalid assumptions for {name}: {error}") from None
    return scenarios


def _projection_columns(projection: Projection) -> dict[str, Decimal | None]:
    return {
        **asdict(projection),
        "modeled_direct_variable_cost_brl": projection.modeled_direct_variable_cost_brl,
        "modeled_contribution_margin_pct": projection.modeled_contribution_margin_pct,
    }


def _observed_columns(observations: list[MonthlyObservation]) -> dict[str, Decimal | int]:
    return {
        "observed_merchandise_brl": sum((row.merchandise_brl for row in observations), Decimal("0.00")),
        "observed_freight_brl": sum((row.freight_brl for row in observations), Decimal("0.00")),
        "observed_source_orders": sum(row.source_orders for row in observations),
        "observed_delivered_orders": sum(row.delivered_orders for row in observations),
    }


def scenario_results(
    observations: list[MonthlyObservation], scenarios: dict[str, Scenario]
) -> tuple[list[dict], list[dict]]:
    monthly = []
    summaries = []
    for scenario in scenarios.values():
        projections = [project(row, scenario) for row in observations]
        monthly.extend(
            {
                "scenario": scenario.name,
                "purchase_month": row.purchase_month,
                **_observed_columns([row]),
                **_projection_columns(projection),
            }
            for row, projection in zip(observations, projections, strict=True)
        )
        summaries.append({
            "scenario": scenario.name,
            "first_purchase_month": observations[0].purchase_month,
            "last_purchase_month": observations[-1].purchase_month,
            "observed_months": len(observations),
            "negative_contribution_months": sum(projection.modeled_contribution_brl < 0 for projection in projections),
            **_observed_columns(observations),
            **_projection_columns(aggregate(projections)),
        })
    return monthly, summaries


def sensitivity_results(
    observations: list[MonthlyObservation], scenarios: dict[str, Scenario]
) -> list[dict]:
    baseline = scenarios["baseline"]
    baseline_contribution = aggregate(project(row, baseline) for row in observations).modeled_contribution_brl
    results = []
    for field in DRIVER_LABELS:
        low_input, high_input = (
            bound(getattr(scenario, field) for scenario in scenarios.values()) for bound in (min, max)
        )
        deltas = []
        for value in (low_input, high_input):
            adjusted = replace(baseline, **{field: value})
            contribution = aggregate(project(row, adjusted) for row in observations).modeled_contribution_brl
            deltas.append(contribution - baseline_contribution)
        low_delta, high_delta = deltas
        results.append({
            "assumption": field,
            "baseline_input": getattr(baseline, field),
            "low_input": low_input,
            "high_input": high_input,
            "baseline_contribution_brl": baseline_contribution,
            "low_input_delta_brl": low_delta,
            "high_input_delta_brl": high_delta,
            "largest_absolute_delta_brl": max(abs(low_delta), abs(high_delta)),
        })
    return sorted(results, key=lambda row: (-row["largest_absolute_delta_brl"], row["assumption"]))


def _money(value: Decimal) -> str:
    return f"BRL {value:,.2f}"


def _delta(value: Decimal) -> str:
    return f"{value:+,.2f}" if value else "0.00"


def render_findings(summary: list[dict], sensitivity: list[dict]) -> str:
    observed = summary[0]
    lines = [
        "# Marketplace contribution-margin scenarios",
        "",
        f"The model covers {observed['observed_months']} observed purchase months from "
        f"{observed['first_purchase_month']} through {observed['last_purchase_month']}. "
        f"The source records {_money(observed['observed_merchandise_brl'])} in merchandise, "
        f"{_money(observed['observed_freight_brl'])} in freight charges, "
        f"{observed['observed_source_orders']:,} source orders, and "
        f"{observed['observed_delivered_orders']:,} delivered orders. Calendar coverage remains unconfirmed.",
        "",
        "All modeled amounts use illustrative inputs. The contribution margin divides modeled contribution "
        "by modeled marketplace commission revenue.",
        "",
        "| Scenario | Commission revenue | Direct variable costs | Contribution | Contribution margin | Negative months |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summary:
        margin = row["modeled_contribution_margin_pct"]
        percentage = f"{margin:.2f}%" if margin is not None else "Unavailable"
        lines.append(
            f"| {row['scenario'].title()} | {_money(row['modeled_commission_revenue_brl'])} | "
            f"{_money(row['modeled_direct_variable_cost_brl'])} | "
            f"{_money(row['modeled_contribution_brl'])} | {percentage} | {row['negative_contribution_months']} |"
        )

    lines.extend([
        "",
        "## Sensitivity around the baseline",
        "",
        "Each row changes one assumption to the lowest and highest configured values. The other assumptions "
        "stay at baseline. The deltas show the change in modeled contribution in BRL.",
        "",
        "| Assumption | Delta at low input | Delta at high input | Largest absolute change |",
        "| --- | ---: | ---: | ---: |",
    ])
    for row in sensitivity:
        lines.append(
            f"| {DRIVER_LABELS[row['assumption']]} | {_delta(row['low_input_delta_brl'])} | "
            f"{_delta(row['high_input_delta_brl'])} | {row['largest_absolute_delta_brl']:,.2f} |"
        )

    largest = sensitivity[0]
    interpretation = (
        f"**{DRIVER_LABELS[largest['assumption']]}** has the largest modeled effect over the tested range."
        if largest["largest_absolute_delta_brl"] else "Contribution stays constant across the tested inputs."
    )
    lines.extend([
        "",
        f"{interpretation} "
        "The sensitivity rows use the same baseline. The scenario totals reflect the combined inputs.",
        "",
        "The scope includes modeled commission revenue, processing expense, fulfillment subsidies, and support costs. "
        "The merchandise refund assumption reduces commission revenue. Fixed expenses and taxes fall outside the model scope.",
        "",
        "[Assumptions and formulas](README.md) · [Scenario totals](summary.csv) · "
        "[Monthly results](monthly.csv) · [Sensitivity detail](sensitivity.csv)",
        "",
    ])
    return "\n".join(lines)


def write_results(
    output_dir: Path, monthly: list[dict], summary: list[dict], sensitivity: list[dict]
) -> None:
    csv_exports = (("monthly.csv", monthly), ("summary.csv", summary), ("sensitivity.csv", sensitivity))
    names = tuple(name for name, _ in csv_exports) + ("findings.md",)
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".profitability-", dir=output_dir) as temporary:
        staging = Path(temporary)
        for name, rows in csv_exports:
            with (staging / name).open("w", encoding="utf-8", newline="") as destination:
                writer = csv.DictWriter(destination, fieldnames=tuple(rows[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
        (staging / "findings.md").write_text(render_findings(summary, sensitivity), encoding="utf-8", newline="\n")
        backups = staging / "previous"
        backups.mkdir()
        for name in names:
            previous = output_dir / name
            if previous.exists():
                copy2(previous, backups / name)

        published = []
        try:
            for name in names:
                (staging / name).replace(output_dir / name)
                published.append(name)
        except OSError:
            for name in reversed(published):
                backup = backups / name
                if backup.exists():
                    backup.replace(output_dir / name)
                else:
                    (output_dir / name).unlink()
            raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--assumptions", type=Path, default=DEFAULT_OUTPUT_DIR / "assumptions.json")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args(argv)
    try:
        observations = load_observations(args.input_dir)
        scenarios = load_scenarios(args.assumptions)
        monthly, summary = scenario_results(observations, scenarios)
        sensitivity = sensitivity_results(observations, scenarios)
        write_results(args.output_dir, monthly, summary, sensitivity)
    except (OSError, ValueError, csv.Error, InvalidOperation) as error:
        parser.exit(1, f"Profitability scenario build failed: {error}\n")
    print(f"Built {len(scenarios)} profitability scenarios for {len(observations)} purchase months.")
    print(f"Reports saved to {args.output_dir.resolve()}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
