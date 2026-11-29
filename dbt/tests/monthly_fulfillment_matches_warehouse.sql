with actual as (
    select month_start, delivered_orders, punctuality_eligible_orders, late_orders,
           late_rate_pct, usable_durations, p90_delivery_days, reviewed_orders,
           review_coverage_pct, paired_duration_review_orders, duration_review_pearson
    from {{ ref('mart_monthly_fulfillment') }}
),
expected as (
    select month_start, delivered_orders, punctuality_eligible_orders, late_orders,
           late_rate_pct, usable_durations, p90_delivery_days, reviewed_orders,
           review_coverage_pct, paired_duration_review_orders, duration_review_pearson
    from {{ source('reporting', 'monthly_fulfillment') }}
)
select coalesce(actual.month_start, expected.month_start) as month_start,
       to_jsonb(actual) as actual,
       to_jsonb(expected) as expected
from actual
full outer join expected using (month_start)
where row(actual.month_start, actual.delivered_orders, actual.punctuality_eligible_orders,
          actual.late_orders, actual.late_rate_pct, actual.usable_durations, actual.reviewed_orders,
          actual.review_coverage_pct, actual.paired_duration_review_orders)
      is distinct from row(expected.month_start, expected.delivered_orders,
                           expected.punctuality_eligible_orders, expected.late_orders,
                           expected.late_rate_pct, expected.usable_durations, expected.reviewed_orders,
                           expected.review_coverage_pct, expected.paired_duration_review_orders)
   or (actual.p90_delivery_days is null) <> (expected.p90_delivery_days is null)
   or abs(actual.p90_delivery_days - expected.p90_delivery_days) > 0.000000001
   or (actual.duration_review_pearson is null) <> (expected.duration_review_pearson is null)
   or abs(actual.duration_review_pearson - expected.duration_review_pearson) > 0.000001
