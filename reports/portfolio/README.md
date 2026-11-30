# Olist portfolio walkthrough

## Five-minute demo

1. **Airflow and warehouse readiness · 1 minute.** Open the successful `olist_warehouse` run. The loader passed all **11 warehouse checks**, then dbt built **10 views** and passed **74 data tests**. Show `build_complete.json` with the batch ID and source fingerprint. The same-source rerun recorded `already_loaded`, reused batch 2, and rechecked the data and models. [Airflow run evidence](../../orchestration/README.md#local-verification) · [Warehouse reconciliation](../warehouse/focused_reconciliation.csv) · [dbt verification](../warehouse/dbt_verification.json)
2. **Commercial and fulfillment in Power BI · 1 minute.** Open the local `data/processed/power-bi/Olist Analytics.pbip` project in Power BI Desktop. On the Commercial Performance and Fulfillment Performance pages, hover over November 2017 on the monthly trends. Each point uses the month buyers placed their orders. November led the reporting window with **BRL 1,010,271.37** in recorded merchandise. **904 of 7,288 eligible deliveries were late (12.40%)**, up from 4.18% in October. For a browser review, use the tracked chart and the brief’s monthly comparison table. [Monthly merchandise chart](../visualizations/olist/01_monthly_merchandise.png) · [Monthly comparison table](../management/decision_brief.md#marketplace-performance) · [Power BI setup](../../dbt/README.md#connect-power-bi)
3. **Ask the analytics assistant · 2 minutes.** Use the prompts below and open the cited evidence. The numeric lookup runs locally against the two read-only dbt views. Definition and management answers use the checked-in documents through LangChain and OpenAI. [Assistant setup and example prompts](../../assistant/README.md#what-it-answers)

   | Prompt | What to look for |
   | --- | --- |
   | What were recorded merchandise and the late delivery rate in November 2017? | The same amount, rate, and delivery counts, citing `analytics.mart_monthly_commercial` and `analytics.mart_monthly_fulfillment`. |
   | How is the late delivery rate defined? | The count of late deliveries divided by the count with a usable punctuality comparison, citing the `late_delivery_rate` metric contract. |
   | Where does management recommend starting the fulfillment diagnostic? | Rio de Janeiro and São Paulo, citing the brief’s decisions and follow-up section. |
   | What was actual net profit in November 2017? | The assistant explains that actual net profit is unavailable and identifies missing financial inputs such as marketplace fees, costs, refunds, and operating expenses. |

4. **Decisions and modeling · 1 minute.** Close with the proposed fulfillment diagnostic and the three modeling results below. [Management decision brief](../management/decision_brief.md#decisions-and-follow-up)

## Modeling results and reproduction

- Marketplace contribution varies with assumptions for commission, refunds, processing, fulfillment subsidies, and support. Commission had the largest modeled effect over the tested range. [Assumptions and reproduction](../profitability/README.md) · [Scenario findings](../profitability/findings.md)
- Customer segment assignments showed little evidence of persistence across the two windows. Agreement was **61.85%**, with **61.94%** expected from segment shares. [Segmentation reproduction](../segmentation/README.md) · [Cross-window findings](../segmentation/findings.md#movement-across-windows)
- The 90-day repeat-purchase model’s average-precision gain over the training-rate baseline was **0.044 percentage points**. Its 95% paired bootstrap interval ran from **−0.077 to +0.247 percentage points**, spanning zero. [Repeat-purchase reproduction](../repeat-purchase/README.md) · [Held-out results](../repeat-purchase/findings.md#held-out-comparison)

## How the pieces connect

```mermaid
flowchart LR
    csv["Olist CSVs"] --> loader["Python loader"]
    loader --> warehouse["PostgreSQL warehouse"]
    warehouse --> dbt["dbt analytics views in PostgreSQL"]
    dbt --> bi["Power BI"]
    dbt --> sql["Assistant monthly lookup"]
    airflow["Airflow"] -. orchestrates .-> loader
    airflow -. orchestrates .-> dbt
    docs["Metric contracts and decision brief"] --> rag["Assistant document retrieval with LangChain"]
    rag <--> openai["OpenAI embeddings and answers"]
```

Numeric lookups use parameterized SQL and return their results locally. Warehouse rows stay in the local lookup path. The document path uses the metric contracts and decision brief for embeddings, then sends the question and retrieved excerpts to generate a cited answer. [Assistant data access and setup](../../assistant/README.md#set-up)

From the repository root, run `python analysis/verify_portfolio.py` to check the tracked report evidence offline. The checked-in figures and analysis also support a browser review. [Olist figure index](../visualizations/olist/chart_index.md) · [Analysis findings](../eda/findings.md)

## Verification record

- The repository-only check passed all four report checks. It reconciled the warehouse evidence and monthly figures, regenerated the scenario reports, and checked the segmentation transitions and repeat-purchase evaluation.
- All 54 analysis tests, five orchestration tests, and ten assistant offline tests passed. The rollback and idempotency case passed in an isolated PostgreSQL database.
- The live PostgreSQL check returned the same November figures through the assistant’s read-only path. The earlier full live assistant evaluation passed all four cases. [Assistant verification](../../assistant/README.md#local-verification)
- The local Power BI project has five report pages with a PostgreSQL-backed semantic model. The tracked charts and tables support the same November example in a browser. Use Power BI Desktop for the live dashboard portion.
