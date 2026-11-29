with expected_customers as (
    select customer_unique_id,
           count(*) as eligible_purchases,
           max(purchase_date) as last_purchase_date,
           date '2018-09-01' - max(purchase_date) as recency_days,
           sum(merchandise_brl) as observed_merchandise_brl,
           case when bool_and(item_coverage_complete) then sum(merchandise_brl) end as complete_merchandise_brl
    from {{ ref('fct_order_performance') }}
    where purchase_date >= date '2017-01-01'
      and purchase_date < date '2018-09-01'
      and order_status = 'delivered'
      and customer_unique_id is not null
    group by customer_unique_id
)
select coalesce(actual.customer_unique_id, expected.customer_unique_id) as customer_unique_id
from {{ ref('mart_customer_rfm') }} as actual
full outer join expected_customers as expected using (customer_unique_id)
where row(actual.customer_unique_id, actual.eligible_purchases, actual.last_purchase_date,
          actual.recency_days, actual.observed_merchandise_brl, actual.complete_merchandise_brl)
      is distinct from row(expected.customer_unique_id, expected.eligible_purchases,
                           expected.last_purchase_date, expected.recency_days,
                           expected.observed_merchandise_brl, expected.complete_merchandise_brl)
   or actual.window_start_date is distinct from date '2017-01-01'
   or actual.window_end_date is distinct from date '2018-09-01'
