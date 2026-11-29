select
    product_id,
    category_name,
    category_name_en,
    reporting_category
from {{ source('warehouse', 'dim_product') }}
