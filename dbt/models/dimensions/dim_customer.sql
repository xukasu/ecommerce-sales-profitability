select customer_unique_id
from {{ source('warehouse', 'dim_customer') }}
