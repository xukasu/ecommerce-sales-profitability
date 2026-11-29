with actual as (
    select month_start, eligible_items, represented_orders, source_order_count,
           merchandise_brl, freight_brl, average_item_value_brl
    from {{ ref('mart_monthly_commercial') }}
),
expected as (
    select month_start, eligible_items, represented_orders, source_order_count,
           merchandise_brl, freight_brl, average_item_value_brl
    from {{ source('reporting', 'monthly_commercial') }}
)
select coalesce(actual.month_start, expected.month_start) as month_start,
       to_jsonb(actual) as actual,
       to_jsonb(expected) as expected
from actual
full outer join expected using (month_start)
where to_jsonb(actual) is distinct from to_jsonb(expected)
