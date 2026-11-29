select
    calendar_date,
    month_start,
    calendar_year,
    calendar_quarter,
    calendar_month,
    iso_weekday
from {{ source('reporting', 'calendar') }}
