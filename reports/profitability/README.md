# Marketplace contribution-margin model

This model estimates hypothetical marketplace contribution for the observed Olist purchase months from January 2017 through August 2018. It combines recorded merchandise, freight charges, and order counts with editable assumptions. Marketplace commission is the modeled revenue source. Seller remittances are outside the contribution calculation. [Management brief](../management/decision_brief.md#decisions-and-follow-up) · [Contribution margin definition](https://openstax.org/books/principles-managerial-accounting/pages/3-1-explain-contribution-margin-and-calculate-contribution-margin-per-unit-contribution-margin-ratio-and-total-contribution-margin)

## Observations

The model joins the existing commercial and fulfillment exports by purchase month. The inputs for the published run reconciled to the PostgreSQL monthly marts at cent and count precision across all 20 observed months. The loader restores cent precision when the CSV contains a floating-point export residual within BRL 0.00000001. Recorded merchandise and freight follow the project's item eligibility and include recorded order statuses. Fulfillment subsidies use delivered orders and support uses all source orders in the purchase month. Calendar coverage remains unconfirmed. [Commercial input](../eda/commercial_monthly.csv) · [Fulfillment input](../eda/fulfillment_monthly.csv) · [dbt models](../../dbt/README.md#models)

## Assumptions and calculation

The rates below are illustrative scenario inputs. They can be edited in the assumptions file as decimal rates, for example `"0.12"` for 12%. [Editable assumptions](assumptions.json)

| Assumption | Adverse | Baseline | Favorable |
| --- | ---: | ---: | ---: |
| Commission on net merchandise | 10.0% | 12.0% | 15.0% |
| Refunded merchandise | 8.0% | 4.0% | 2.0% |
| Payment processing rate | 4.0% | 3.0% | 2.4% |
| Subsidy per delivered order | BRL 6.00 | BRL 4.00 | BRL 2.00 |
| Support cost per source order | BRL 0.80 | BRL 0.50 | BRL 0.30 |

| Line item | Monthly calculation |
| --- | --- |
| Modeled refunded merchandise | Recorded merchandise × refund rate. |
| Modeled commission revenue | (Recorded merchandise − modeled refunded merchandise) × commission rate. |
| Modeled payment processing expense | (Recorded merchandise + recorded freight charges) × processing rate. The sum is a proxy for the processing base. This scenario assumes that fees are retained on refunded charges. |
| Modeled fulfillment subsidy | Delivered orders × assumed subsidy per delivered order. |
| Modeled support expense | Source orders × assumed support cost per source order. |
| Modeled contribution | Commission revenue less processing expense, fulfillment subsidies, and support expense. |
| Modeled contribution margin | Modeled contribution ÷ modeled commission revenue × 100. A zero revenue denominator leaves the margin blank. |

The model rounds monthly monetary line items to cents with `ROUND_HALF_UP`, then adds the rounded months. It computes the period margin from total commission and total contribution. Each sensitivity row changes one assumption across the configured numerical range and holds the other inputs at baseline. Rows are ranked by the greatest absolute change from baseline contribution.

The scope covers modeled direct variable expenses. Fixed operating expenses and taxes fall outside the contribution calculation. For an actual margin analysis, reconcile transaction-level fees, refunds, payment processing charges, and marketplace-funded fulfillment and support costs. [Profitability scenario contract](../../warehouse/metric_contracts.csv)

## Reproduce the results

From the repository root in PowerShell, run the model and focused tests.

```powershell
$python = '.\.venv\Scripts\python.exe'
& $python analysis/profitability_scenario_analyzer.py
& $python -m unittest discover -s analysis -p test_profitability_model.py -v
```

The default input directory is `reports/eda`. For an isolated run, use `--assumptions` with a separate JSON file or `--output-dir` with a separate destination. Use `--input-dir` when running against another pair of compatible monthly exports.

| Output | Grain |
| --- | --- |
| [Scenario totals](summary.csv) | One row per scenario across the observed months. |
| [Monthly results](monthly.csv) | One row per scenario and purchase month. |
| [Sensitivity results](sensitivity.csv) | One row per input, with low and high deltas in BRL. |
| [Findings](findings.md) | Published scenario comparison and ranked sensitivity. |
