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

The migrations target PostgreSQL 17 or newer. Apply them in order to an empty analytics database. Each migration runs in its own transaction. Run the SQL fixture suites in a separate development database. Both suites roll back their fixture rows. The 34 fixture assertions and the full Olist load were verified on PostgreSQL 17.12. [PostgreSQL constraints](https://www.postgresql.org/docs/17/ddl-constraints.html)

```powershell
psql -X -v ON_ERROR_STOP=1 -d olist_analytics -f warehouse/migrations/001_create_warehouse.sql
psql -X -v ON_ERROR_STOP=1 -d olist_analytics -f warehouse/migrations/002_create_reporting_views.sql
psql -X -v ON_ERROR_STOP=1 -d olist_analytics -f warehouse/migrations/003_create_business_metrics.sql
```

## Load and reconcile

From the repository root, install the pinned Python dependencies and point `OLIST_WAREHOUSE_DSN` at the migrated database. The example uses PostgreSQL's default TCP port. Match the host, port, database, and user to your instance. Configure a PostgreSQL password file outside the repository and use `PGPASSFILE` if it is stored at a custom path. [PostgreSQL password file](https://www.postgresql.org/docs/17/libpq-pgpass.html)

```powershell
python -m pip install -r requirements.txt
$env:OLIST_WAREHOUSE_DSN = 'host=127.0.0.1 port=5432 dbname=olist_analytics user=olist_loader'
python -W error analysis/warehouse_loader.py --source-dir data/raw --report-dir reports/warehouse
```

The loader validates the eight CSV files used by the warehouse. It identifies the snapshot by a SHA-256 fingerprint over the source filenames and file contents, and verifies those files again after preparation. It writes dimensions, orders, items, payments, and review aggregates in one transaction using PostgreSQL `COPY`. Before committing, it checks destination counts, fact batch attribution, exact BRL totals, review totals, and the 11 focused metrics. A failed check rolls back the batch and its rows. A rerun of the same extract rechecks the existing rows without appending a batch. A different extract requires an empty migrated target. A reporting failure after commit can be retried with the same extract and a writable report directory.

The full source snapshot and the focused business metrics have different coverage. The focused purchase window is `[2017-01-01, 2018-09-01)`. Eligible item totals include all recorded order statuses. The customer snapshot uses the same exclusive end date. Recheck the committed warehouse with the read-only SQL below and confirm that every `matches` value is true. [Load summary](../reports/warehouse/load_summary.json) · [Focused reconciliation results](../reports/warehouse/focused_reconciliation.csv)

```powershell
psql -X -v ON_ERROR_STOP=1 -d $env:OLIST_WAREHOUSE_DSN -f warehouse/checks/focused_olist_reconciliation.sql
```

| Focused Olist checkpoint | Expected result after a reconciled load |
| --- | ---: |
| Eligible items | 112,279 |
| Recorded merchandise | R$13,541,712.78 |
| Delivered orders | 96,211 |
| Eligible punctuality comparisons | 96,203 |
| Late eligible deliveries | 6,531 |
| Complete duration and review pairs | 95,560 |
| Pearson correlation between duration and review score | −0.334606037060291 |
| Observed sellers | 3,068 |
| Sellers reaching 80% of merchandise | 541 |
| Customers with an eligible delivered purchase | 93,104 |
| Customers with multiple eligible purchases | 2,789 |

## Test the loader

```powershell
python -W error -m unittest discover -s analysis -p 'test_warehouse*.py' -b -v
```

To run the transactional test, apply all three migrations to a fresh database named `olist_warehouse_test`, set `OLIST_WAREHOUSE_TEST_DSN` to its connection settings, and rerun the command. This test deliberately triggers a reconciliation failure, checks rollback across all tables, then commits a single synthetic batch to verify rerun behavior. Use a fresh test database for each run. The SQL fixture suites can run against the empty test database before this test.
