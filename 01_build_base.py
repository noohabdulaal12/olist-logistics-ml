from pathlib import Path
import duckdb

RAW = Path("data")
OUT = Path("processed/olist_base.parquet")
OUT.parent.mkdir(parents=True, exist_ok=True)

con = duckdb.connect()

con.execute(f"""
COPY (
    WITH geo AS (
        SELECT
            geolocation_zip_code_prefix AS zip_prefix,
            AVG(geolocation_lat) AS lat,
            AVG(geolocation_lng) AS lng
        FROM read_csv_auto('{RAW / "olist_geolocation_dataset.csv"}')
        GROUP BY 1
    ),
    orders AS (
        SELECT *
        FROM read_csv_auto('{RAW / "olist_orders_dataset.csv"}')
        WHERE order_status = 'delivered'
          AND order_purchase_timestamp IS NOT NULL
          AND order_delivered_customer_date IS NOT NULL
          AND order_estimated_delivery_date IS NOT NULL
    )
    SELECT
        o.order_id,
        oi.order_item_id,
        oi.product_id,
        p.product_category_name AS category,
        oi.seller_id,
        o.customer_id,
        c.customer_state,
        s.seller_state,
        o.order_purchase_timestamp,
        o.order_approved_at,
        o.order_delivered_carrier_date,
        o.order_delivered_customer_date,
        o.order_estimated_delivery_date,
        oi.price,
        oi.freight_value,
        p.product_weight_g,
        (o.order_delivered_customer_date > o.order_estimated_delivery_date)::INT AS is_late,
        DATE_DIFF('day', o.order_purchase_timestamp, o.order_delivered_customer_date) AS actual_days,
        DATE_DIFF('day', o.order_purchase_timestamp, o.order_estimated_delivery_date) AS est_days,
        g_s.lat AS seller_lat,
        g_s.lng AS seller_lng,
        g_c.lat AS cust_lat,
        g_c.lng AS cust_lng
    FROM orders o
    JOIN read_csv_auto('{RAW / "olist_order_items_dataset.csv"}') oi USING (order_id)
    LEFT JOIN read_csv_auto('{RAW / "olist_products_dataset.csv"}') p USING (product_id)
    LEFT JOIN read_csv_auto('{RAW / "olist_customers_dataset.csv"}') c USING (customer_id)
    LEFT JOIN read_csv_auto('{RAW / "olist_sellers_dataset.csv"}') s USING (seller_id)
    LEFT JOIN geo g_s ON s.seller_zip_code_prefix = g_s.zip_prefix
    LEFT JOIN geo g_c ON c.customer_zip_code_prefix = g_c.zip_prefix
) TO '{OUT}' (FORMAT PARQUET, COMPRESSION ZSTD);
""")

print(f"Saved {OUT}")