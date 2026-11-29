with seller_totals as (
    select seller_id, sum(price_brl) as merchandise_brl
    from {{ ref('fct_order_items') }}
    where purchase_date >= date '2017-01-01'
      and purchase_date < date '2018-09-01'
    group by seller_id
),
ranked as (
    select seller_id, merchandise_brl,
           row_number() over seller_order as seller_rank,
           sum(merchandise_brl) over seller_order as cumulative_merchandise_brl,
           sum(merchandise_brl) over () as total_brl
    from seller_totals
    window seller_order as (
        order by merchandise_brl desc, seller_id collate "C"
        rows between unbounded preceding and current row
    )
),
expected_sellers as (
    select seller_id, merchandise_brl, seller_rank, cumulative_merchandise_brl,
           100.0 * cumulative_merchandise_brl / nullif(total_brl, 0) as cumulative_merchandise_share_pct
    from ranked
)
select coalesce(actual.seller_id, expected.seller_id) as seller_id
from {{ ref('mart_seller_concentration') }} as actual
full outer join expected_sellers as expected using (seller_id)
where row(actual.seller_id, actual.merchandise_brl, actual.seller_rank,
          actual.cumulative_merchandise_brl, actual.cumulative_merchandise_share_pct)
      is distinct from row(expected.seller_id, expected.merchandise_brl, expected.seller_rank,
                           expected.cumulative_merchandise_brl, expected.cumulative_merchandise_share_pct)
   or actual.window_start_date is distinct from date '2017-01-01'
   or actual.window_end_date is distinct from date '2018-09-01'
