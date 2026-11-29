select
    seller_id,
    seller_state
from {{ source('warehouse', 'dim_seller') }}
