# E-Commerce Sales & Profitability Analysis

This project turns the public [Olist Brazilian e-commerce dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) into a reproducible analytics and decision support system. It covers sales, customer behavior, seller performance, delivery reliability, and customer reviews. Seller acquisition and marketing funnel data are planned inputs.

The five-minute portfolio walkthrough follows the November 2017 commercial and fulfillment figures from the verified warehouse through Power BI and the cited analytics assistant. It also includes a repository-only verification command. [Portfolio walkthrough](reports/portfolio/README.md)

## Business questions

- How do recorded merchandise, order volume, and product mix change across time, categories, and regions?
- Which sellers contribute the most merchandise, and where do delivery or service outcomes warrant investigation?
- What do purchase frequency, retention cohorts, and customer value measures show within the available observation windows?
- Which profitability scenarios are plausible when fees, fulfillment costs, and other explicitly stated assumptions are applied?

Recorded merchandise and freight charges describe transactions. Estimating actual profit requires reliable costs, marketplace fees, refunds, and operating expenses. Publish modeled profitability as a scenario with its assumptions and keep it separate from observed financial values.

## Target system

| Component | Planned deliverable |
| --- | --- |
| Data pipeline | Reproducible ingestion, validation, and reconciliation. PostgreSQL stores the data, dbt builds documented and tested analytical models, and Apache Airflow schedules the workflow. |
| Analytics and reporting | A documented metric catalog, Power BI dashboards for commercial, customer, seller, and fulfillment performance, and a concise decision brief with traceable evidence. |
| Financial scenarios | An assumption-driven profitability model with sensitivity analysis and clear limits on interpretation. |
| Machine learning | Validated customer segmentation and selected predictive workflows using scikit-learn when the data supports them. |
| Natural-language analytics | An assistant built with the OpenAI API and LangChain that uses governed metrics, authenticated data access, and retrieval from project documentation to answer business questions with sources. |

## Current implementation

The Python analysis integrates eight Olist tables. It validates and reconciles the data, summarizes marketplace and seller activity, analyzes delivery and reviews, builds customer RFM measures and retention cohorts, and generates statistical and visual reports. The focused visualization report covers purchases from January 1, 2017 to September 1, 2018, with the end date excluded. Its calendar source coverage remains unconfirmed.

The [comprehensive EDA report](reports/eda/findings.md) reconciles commercial, fulfillment, seller, and customer metrics for the focused window. It decomposes the October-to-November 2017 merchandise change and tests whether the late-delivery increase remains after holding customer-state shares at baseline levels.

The PostgreSQL warehouse contains the validated Olist snapshot, canonical tables, SQL reporting views, and metric contracts. The transactional loader stored 99,441 orders, 112,650 items, and 103,886 payment observations in the local warehouse. [Warehouse setup](warehouse/README.md) · [Load summary](reports/warehouse/load_summary.json)

The dbt layer publishes 10 analytical views in the `analytics` schema for Power BI. All 74 dbt data tests passed, including the comparison to all 11 published checkpoints for the focused window. [dbt setup and Power BI handoff](dbt/README.md) · [Verification results](reports/warehouse/dbt_verification.json)

The local Power BI project contains Commercial, Fulfillment, Customer, and Seller Performance pages and a Model Verification page. The management decision brief synthesizes the results and proposes follow-up on fulfillment, peak-period seller capacity, customer repeat purchasing, and cost inputs. [Management decision brief](reports/management/decision_brief.md)

The Airflow workflow validates and reconciles the warehouse before building and testing the dbt models. It records a readiness receipt with the warehouse batch and source fingerprint after both stages succeed. [Orchestration setup and verification](orchestration/README.md)

The command-line analytics assistant uses the OpenAI API and LangChain to answer questions from the metric contracts and management brief. It reads monthly merchandise and late-delivery figures from two dbt views using parameterized, read-only queries. The evaluation checks document citations, supported warehouse figures, and questions with insufficient evidence. [Assistant setup and evaluation](assistant/README.md)

The marketplace contribution model applies editable commission, refund, processing, fulfillment subsidy, and support assumptions to the verified Olist monthly observations. It builds three modeled scenarios and ranks the effect of changing each assumption. [Profitability model and results](reports/profitability/README.md)

The customer segmentation pipeline fits K-means groups from delivered-purchase recency, frequency, and recorded merchandise. It scores a later window with the same model and reports agreement, movement, and profiles for both windows. [Customer segmentation and validation](reports/segmentation/README.md)

The 90-day repeat-purchase evaluation compares a training-prevalence baseline with logistic regression on a later customer cohort. The average-precision interval includes zero, so ranking improvement remains inconclusive for purchase calendar and destination-state features. [Repeat-purchase evaluation](reports/repeat-purchase/README.md)

## Repository structure

| Path | Contents |
| --- | --- |
| [`analysis/`](analysis/) | Python entry points for source validation, integration, analytical reporting, and warehouse loading. |
| [`reports/visualizations/olist/`](reports/visualizations/olist/chart_index.md) | Focused Olist figures, chart data, coverage counts, and report index. |
| [`reports/visualizations/synthetic/`](reports/visualizations/synthetic/chart_index.md) | Figures and expected outputs from synthetic validation fixtures. |
| [`reports/eda/`](reports/eda/findings.md) | Integrated findings, metric catalog, source coverage, and customer-state sensitivity tables. |
| [`reports/warehouse/`](reports/warehouse/load_summary.json) | Recorded warehouse row counts, exact monetary totals, and focused reconciliation results. |
| [`reports/management/`](reports/management/decision_brief.md) | Management decisions, supporting metrics, and proposed follow-up. |
| [`reports/profitability/`](reports/profitability/README.md) | Marketplace contribution assumptions, scenario results, and sensitivity. |
| [`reports/segmentation/`](reports/segmentation/README.md) | Customer segment profiles, model selection, and cross-window validation. |
| [`reports/repeat-purchase/`](reports/repeat-purchase/README.md) | Repeat-purchase cohort audit, held-out metrics, and uncertainty. |
| [`reports/portfolio/`](reports/portfolio/README.md) | End-to-end demo, reviewer evidence, and verification. |
| [`warehouse/`](warehouse/README.md) | PostgreSQL migrations, metric contracts, fixture tests, and post-load reconciliation. |
| [`dbt/`](dbt/README.md) | Analytical models, data tests, PostgreSQL role setup, and Power BI connection guidance. |
| [`orchestration/`](orchestration/README.md) | Airflow Dag, workflow jobs, and run verification. |
| [`assistant/`](assistant/README.md) | Olist assistant, read-only warehouse queries, and evaluation. |
| [`requirements.txt`](requirements.txt) | Pinned Python dependencies. |
| `data/raw/` | Local source CSVs. Raw inputs and generated intermediate datasets are excluded from version control. |

The root-level text reports contain historical integration, seller, and temporal results.

## Run the analysis

From the repository root, use the project's Python environment:

```powershell
python -m pip install -r requirements.txt

python -W error analysis/statistical_performance_analyzer.py --test
python -W error analysis/visual_performance_analyzer.py --test
python analysis/visual_performance_analyzer.py --demo
python analysis/comprehensive_eda_analyzer.py
python -W error analysis/comprehensive_eda_analyzer.py --test
python -W error analysis/comprehensive_eda_analyzer.py --build-report
```

The default EDA command audits the visualization exports. `--build-report` validates the local Olist CSVs and writes the findings and evidence tables to `reports/eda/`. It compares October and November 2017, with March 2018 as a reference month. Use `--baseline-month`, `--comparison-month`, and `--reference-month` to change those months, `--min-state-comparisons` to change the primary support threshold, or `--output-dir` to save a separate report. Both production entry points accept `--start`, `--end`, and `--snapshot` for the analysis boundaries. To run the isolated delivery sensitivity scenario, use `python analysis/statistical_performance_analyzer.py --delivery-sensitivity`.

## Engineering conventions

- Name modules, functions, reports, and test fixtures after the business process or system behavior they represent.
- Use docstrings to explain purpose, inputs, outputs, and constraints. Reserve comments for assumptions, data contracts, or decisions that the code alone does not explain.
- State the unit of analysis, date boundaries, and eligibility rule for published metrics. Preserve coverage counts, reconcile aggregated totals, and label synthetic results separately.
- Keep raw inputs and credentials outside version control. Review generated reports alongside the corresponding analytical changes.
