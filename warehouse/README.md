# PostgreSQL warehouse

The first warehouse release defines canonical Olist records, reporting views, and metric contracts for the dashboard. The design separates item, order, payment, and review observations so financial and operational totals can be reconciled independently. [Metric contracts](metric_contracts.csv) · [Verified EDA baseline](../reports/eda/findings.md)

## Data model

```mermaid
erDiagram
    DIM_DATE o|--o{ FACT_ORDER : purchase_date
    DIM_CUSTOMER o|--o{ FACT_ORDER : customer_unique_id
    FACT_ORDER ||--o{ FACT_ORDER_ITEM : order_id
    FACT_ORDER ||--o{ FACT_ORDER_PAYMENT : order_id
    FACT_ORDER ||--o| FACT_ORDER_REVIEW : order_id
    DIM_PRODUCT ||--o{ FACT_ORDER_ITEM : product_id
    DIM_SELLER ||--o{ FACT_ORDER_ITEM : seller_id
    LOAD_BATCH ||--o{ FACT_ORDER : load_batch_id
    LOAD_BATCH ||--o{ FACT_ORDER_ITEM : load_batch_id
    LOAD_BATCH ||--o{ FACT_ORDER_PAYMENT : load_batch_id
    LOAD_BATCH ||--o{ FACT_ORDER_REVIEW : load_batch_id
```

| Object | Grain and key | Load contract |
| --- | --- | --- |
| `warehouse.load_batch` | One ingestion batch, `load_batch_id` | Record a stable source extract identifier. Each fact references its ingestion batch. |
| `warehouse.dim_date` | One calendar day, `calendar_date` | Populate every finite date in the intended calendar span before loading orders. |
| `warehouse.dim_customer` | One durable customer, `customer_unique_id` | Use the stable source identity across purchases. Keep the source order-specific `customer_id` and destination state on the order fact. |
| `warehouse.dim_product` | One source product, `product_id` | Prefer English category, then Portuguese, then `Unknown category`. Preserve a dimension row for each known product ID, even if category attributes are unavailable. |
| `warehouse.dim_seller` | One seller, `seller_id` | Store a current seller state if known. Customer destination state stays on its order fact. |
| `warehouse.fact_order` | One validated source order, `order_id` | Retain all accepted statuses and available lifecycle timestamps. Unknown purchase dates and customer identities remain null. |
| `warehouse.fact_order_item` | One eligible item, `(order_id, order_item_id)` | Store exact BRL merchandise and freight independently. Normalize keys and validate cent precision before loading. |
| `warehouse.fact_order_payment` | One accepted payment event, `(order_id, payment_sequential)` | Apply the existing source-key and duplicate policy upstream. Retain payment amounts separately from merchandise and freight. |
| `warehouse.fact_order_review` | At most one accepted review aggregate per order, `order_id` | Store observed count, valid-score count, sum of valid source scores, and identity flag. Derive the order mean from sum and count. |

Olist purchase and delivery timestamps are treated as source-local wall-clock values. The load records `purchase_date` as the date of `purchase_ts`. Estimated delivery is a source-local calendar date. A delivered order with fewer or invalid lifecycle timestamps remains in the order population so coverage can be measured. Order-level payment and item subtotals are unavailable when no eligible events exist. A recorded amount of zero remains zero.

The order review aggregate is built after applying the existing exact-duplicate and review-score rules. Retain the review identity issue flag for a separate sensitivity analysis. The snapshot records observed order status, so RFM describes purchases before the selected cutoff, using their recorded delivered status. It does not reconstruct what the system knew historically at that cutoff.

## Reporting entry points

| Object | Grain | Purpose |
| --- | --- | --- |
| `reporting.calendar` | Calendar date | Date filters and calendar grouping. |
| `reporting.order_items` | Order item | Merchandise, freight, product, and seller analysis. Purchase date and order status come from the parent order. |
| `reporting.order_performance` | Order | Order status, eligibility, delivery duration, punctuality, reviews, and independently aggregated money. |
| `reporting.monthly_commercial` | Observed purchase month | Item amounts, eligible items, represented orders, all validated source orders, and average value per item. |
| `reporting.monthly_fulfillment` | Observed purchase month | Delivery counts, known-punctuality denominator, late rate, P90, review coverage, complete-pair count, and Pearson correlation. |
| `reporting.customer_rfm(start, snapshot)` | Eligible customer for a specified window | Recency, purchase frequency, observed merchandise, and merchandise with complete item coverage. |
| `reporting.repeat_customer_rate(start, snapshot)` | One window | Eligible customer count, repeat customer count, and observed repeat rate. |
| `reporting.seller_concentration(start, end)` | One window | Seller count, 80% crossing, top 20% seller share, and total recorded merchandise. |

For Power BI, connect dimensions to reporting facts using one-to-many relationships. Keep the item and order facts separate. Product and seller filters belong to item metrics unless an explicit order allocation rule is approved. A represented order can appear in several product groups, so recompute distinct counts at the requested report level. Recompute rates from counts and use the eligible order rows for percentiles and correlations. SQL columns ending in `_pct` use 0–100. Divide them by 100 before applying a Power BI percent display format. [Power BI star schema guidance](https://learn.microsoft.com/en-us/power-bi/guidance/star-schema)

Only the observed purchase months appear in the monthly views. A month with source orders and unavailable item totals retains its order count and has null item amounts. Calendar coverage remains a separate data-quality question. Keep verified month-over-month growth, Spearman correlation, and the state-mix comparison in their current analysis layer until the corresponding SQL contracts are implemented. Profitability scenarios require separate cost inputs, assumptions, and validation.

## Apply and verify

The migrations target PostgreSQL 17 or newer. The scripts create the schemas in order, with each migration in its own transaction. Use the PostgreSQL client connected to an empty analytics database you control. Run the fixture tests in a development database. Each suite rolls back its inserted rows. The 34 fixture assertions were executed in isolated PostgreSQL 19.0 using PGlite 0.6.1. [PostgreSQL constraints](https://www.postgresql.org/docs/17/ddl-constraints.html) · [PGlite runtime](https://pglite.dev/docs/)

```powershell
psql -X -v ON_ERROR_STOP=1 -d olist_analytics -f warehouse/migrations/001_create_warehouse.sql
psql -X -v ON_ERROR_STOP=1 -d olist_analytics -f warehouse/migrations/002_create_reporting_views.sql
psql -X -v ON_ERROR_STOP=1 -d olist_analytics -f warehouse/migrations/003_create_business_metrics.sql
psql -X -v ON_ERROR_STOP=1 -d olist_analytics -f warehouse/tests/reporting_contracts.sql
psql -X -v ON_ERROR_STOP=1 -d olist_analytics -f warehouse/tests/business_metrics_contracts.sql
```

## Load and reconcile

1. Export validated, normalized records from the Python integration workflow into a staging area with a batch identifier. Reject invalid business keys and precision before writing facts. Keep rejected-row counts and reasons for audit.
2. Load dates and other dimensions first, then orders, items, payments, and order review aggregates. Use a controlled transaction and define a rerun strategy around the source keys. Derive the order coverage flags from validation evidence.
3. Reconcile row counts, keys, and exact BRL totals before exposing a batch to reporting. Compare the warehouse window `[2017-01-01, 2018-09-01)` against the published checkpoints below. Default item totals include eligible items regardless of order status. Use the same exclusive date for the customer snapshot in this comparison.
4. Set up separate loader and reporting roles in the target database. Give the reporting connection only the access needed for approved views and dimensions. Keep database credentials outside version control.

After loading the matching source extract, run the [focused Olist reconciliation query](checks/focused_olist_reconciliation.sql). Review the `matches` column for all eleven metrics before using the loaded tables. The check is read-only and deliberately returns mismatches against an empty warehouse.

```powershell
psql -X -v ON_ERROR_STOP=1 -d olist_analytics -f warehouse/checks/focused_olist_reconciliation.sql
```

| Focused Olist checkpoint | Expected result after a reconciled load |
| --- | ---: |
| Eligible items | 112,279 |
| Recorded merchandise | R$13,541,712.78 |
| Eligible punctuality comparisons | 96,203 |
| Late eligible deliveries | 6,531 |
| Complete duration and review pairs | 95,560 |
| Sellers reaching 80% of merchandise | 541 |
| Customers with an eligible delivered purchase | 93,104 |
| Customers with multiple eligible purchases | 2,789 |

The initial migrations define storage and reporting. The source loader, database permissions, dbt models, and dashboard connection are separate implementation steps.
