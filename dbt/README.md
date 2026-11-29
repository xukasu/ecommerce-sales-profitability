# dbt analytics for Olist

The dbt project publishes PostgreSQL views for Power BI in the `analytics` schema. The source loader validates and populates the warehouse snapshot. dbt reads the warehouse and its reporting interfaces, manages the analytical definitions, and tests the published views. [Warehouse setup and load](../warehouse/README.md)

## Models

| Model | Grain and intended use |
| --- | --- |
| `dim_date` | One local calendar day for purchase date and purchase month filters. |
| `dim_customer` | One durable customer ID across orders. |
| `dim_product` | One product ID with the reporting category selected upstream. |
| `dim_seller` | One seller ID with its source state when available. |
| `fct_order_items` | One accepted item by order ID and item position. Use for merchandise, recorded freight, and seller or category performance. |
| `fct_order_performance` | One validated order. Use for delivered orders, punctuality eligibility, elapsed delivery, reviews, and observed order-level item and payment totals. |
| `mart_monthly_commercial` | One observed purchase month. Includes item and order populations, recorded amounts, and average item value. |
| `mart_monthly_fulfillment` | One observed purchase month. Includes coverage counts, late rate, delivery P90, and duration–review Pearson correlation. |
| `mart_customer_rfm` | One eligible customer in the focused window. Includes recency, purchase frequency, and observed and complete merchandise amounts. |
| `mart_seller_concentration` | One contributing seller in the focused window. Includes merchandise, rank, and cumulative share across all contributing sellers. |

The customer and seller marts use the published half-open purchase window `[2017-01-01, 2018-09-01)`. Their date columns identify the window used to calculate those snapshots. The date, item, order, and monthly models cover the full source snapshot. [Metric definitions](../warehouse/metric_contracts.csv) · [Focused reporting evidence](../reports/warehouse/focused_reconciliation.csv)

## Build locally

Start PostgreSQL and load the warehouse using the three SQL migrations and the Olist loader. The role setup script expects a new `analytics` schema and role names on the PostgreSQL instance. Apply it once as a database administrator, then grant `olist_dbt_transform` to the dbt login with `INHERIT FALSE`. Grant `olist_bi_reader` to the Power BI login so it can query published views. With a custom target schema, provision its ownership and reader permissions before building. [PostgreSQL role membership](https://www.postgresql.org/docs/17/role-membership.html)

```powershell
psql -X -v ON_ERROR_STOP=1 -d olist_analytics -f dbt/setup_roles.sql
```

```sql
GRANT olist_dbt_transform TO your_dbt_login WITH INHERIT FALSE;
GRANT olist_bi_reader TO your_power_bi_login;
```

From the repository root, use a Python 3.13 environment for dbt. On Windows, a short environment path helps when installing dependencies with deeply nested files. Set the PostgreSQL login and any connection overrides for your instance. Use an existing PostgreSQL password file or set `DBT_ENV_SECRET_OLIST_PASSWORD` in the session through your credential manager. [dbt PostgreSQL connection configuration](https://docs.getdbt.com/docs/local/connect-data-platform/postgres-setup) · [PostgreSQL password file](https://www.postgresql.org/docs/17/libpq-pgpass.html)

```powershell
$dbtEnv = Join-Path $env:LOCALAPPDATA 'olist-dbt'
py -3.13 -m venv $dbtEnv
& "$dbtEnv/Scripts/python.exe" -m pip install -r dbt/requirements.txt

$env:OLIST_DBT_USER = 'your_dbt_login'
$env:OLIST_DBT_ROLE = 'olist_dbt_transform'
$env:OLIST_DBT_HOST = '127.0.0.1'
$env:OLIST_DBT_PORT = '5432'
$env:OLIST_DBT_DATABASE = 'olist_analytics'
$env:OLIST_DBT_SCHEMA = 'analytics'
$env:PGPASSFILE = 'C:/path/to/private/pgpass.conf'

& "$dbtEnv/Scripts/dbt.exe" debug --project-dir dbt --profiles-dir dbt
& "$dbtEnv/Scripts/dbt.exe" build --project-dir dbt --profiles-dir dbt
& "$dbtEnv/Scripts/dbt.exe" docs generate --project-dir dbt --profiles-dir dbt
```

`dbt build` verifies source and model keys, relationships, model grains, and the published metric definitions. The focused Olist test compares the final dbt fact, customer, and seller models with all 11 published checkpoints. When developing against a different extract, use `--vars '{"verify_focused_olist_baseline": false}'` to skip only the fixed Olist comparison. Run with the default settings when verifying the published Olist snapshot. [dbt data tests](https://docs.getdbt.com/docs/build/data-tests)

The local build on PostgreSQL 17.12 published all 10 views, passed 74 data tests, and generated the dbt documentation catalog. The read-only BI role could query every view and reproduced all 11 focused results. Both monthly marts cover 25 observed months. The focused customer and seller marts contain 93,104 customers and 3,068 sellers, respectively. [Verification results](../reports/warehouse/dbt_verification.json)

## Connect Power BI

- Use the PostgreSQL connector and the BI reader login. Import the needed views from `analytics`. For the current local instance, the port is `55432`. [Power BI PostgreSQL connector](https://learn.microsoft.com/en-us/power-query/connectors/postgresql)
- Connect `dim_date.calendar_date` and `dim_customer.customer_unique_id` to their matching purchase-date and customer fields on both facts. Connect `dim_product.product_id` and `dim_seller.seller_id` to `fct_order_items`. Use one-to-many relationships with single-direction filtering from dimension to fact. Keep the two facts at their respective grains. [Power BI star schema guidance](https://learn.microsoft.com/en-us/power-bi/guidance/star-schema)
- Use monthly marts for month-level navigation. Across months, calculate the late rate as total late orders divided by total punctuality-eligible orders. Recompute distinct order counts, P90, and Pearson correlation at the requested grain from the relevant fact rows. Recompute seller rankings and customer RFM from the facts for a different window.
- SQL fields ending in `_pct` use a 0–100 scale. Divide by 100 when using the Power BI percent display format. Merchandise, freight charges, and recorded payments describe distinct financial observations. Profitability modeling requires separate cost and fee inputs.
