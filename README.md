# E-Commerce Sales & Profitability Analysis

This project turns the public [Olist Brazilian e-commerce dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) into a reproducible analytics and decision support system. It covers sales, customer behavior, seller performance, delivery reliability, and customer reviews. Seller acquisition and marketing funnel data are planned inputs.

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

The comprehensive EDA entry point audits the exported report across items, orders, sellers, and customers, reconciles the October-to-November 2017 merchandise change, and runs a synthetic route-mix analysis. The integrated findings report and subgroup sensitivity analysis are in progress. The database, scheduled pipeline, dashboards, scenario model, predictive workflows, and assistant are planned.

## Repository structure

| Path | Contents |
| --- | --- |
| [`analysis/`](analysis/) | Python entry points for data quality, integration, commercial, temporal, statistical, visualization, and comprehensive exploratory analysis. |
| [`reports/visualizations/olist/`](reports/visualizations/olist/chart_index.md) | Focused Olist figures, chart data, coverage counts, and report index. |
| [`reports/visualizations/synthetic/`](reports/visualizations/synthetic/chart_index.md) | Figures and expected outputs from synthetic validation fixtures. |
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
```

The report audit reads the committed visualization exports. The visualization command without `--demo` loads the local Olist data and regenerates the focused analysis. Use `--start`, `--end`, and `--snapshot` to change the observation window, or `--output-dir` to save the results elsewhere. To run the isolated delivery sensitivity scenario, use `python analysis/statistical_performance_analyzer.py --delivery-sensitivity`.

## Engineering conventions

- Name modules, functions, reports, and test fixtures after the business process or system behavior they represent.
- Use docstrings to explain purpose, inputs, outputs, and constraints. Reserve comments for assumptions, data contracts, or decisions that the code alone does not explain.
- State the unit of analysis, date boundaries, and eligibility rule for published metrics. Preserve coverage counts, reconcile aggregated totals, and label synthetic results separately.
- Keep raw inputs and credentials outside version control. Review generated reports alongside the corresponding analytical changes.
