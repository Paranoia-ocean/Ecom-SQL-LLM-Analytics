-- ============================================================================
-- Olist 跨境电商数仓建表与索引脚本 (SQLite 3 / 兼容标准 SQL)
-- 架构分层：ODS 业务基表 (9张) + DWD 订单粒度分析宽表视图 (v_order_master)
-- ============================================================================

PRAGMA foreign_keys = OFF;

DROP VIEW IF EXISTS v_order_master;
DROP TABLE IF EXISTS order_reviews;
DROP TABLE IF EXISTS order_payments;
DROP TABLE IF EXISTS order_items;
DROP TABLE IF EXISTS orders;
DROP TABLE IF EXISTS customers;
DROP TABLE IF EXISTS products;
DROP TABLE IF EXISTS sellers;
DROP TABLE IF EXISTS category_translation;
DROP TABLE IF EXISTS dim_geolocation;

-- 1. 客户维度表（注意：customer_id 为订单级代理键，customer_unique_id 为真实用户 ID）
CREATE TABLE customers (
    customer_id              TEXT PRIMARY KEY,
    customer_unique_id       TEXT NOT NULL,
    customer_zip_code_prefix TEXT,
    customer_city            TEXT,
    customer_state           TEXT
);

-- 2. 订单主表（事实表核心）
CREATE TABLE orders (
    order_id                      TEXT PRIMARY KEY,
    customer_id                   TEXT NOT NULL,
    order_status                  TEXT NOT NULL,
    order_purchase_timestamp      TEXT,
    order_approved_at             TEXT,
    order_delivered_carrier_date  TEXT,
    order_delivered_customer_date TEXT,
    order_estimated_delivery_date TEXT,
    FOREIGN KEY (customer_id) REFERENCES customers(customer_id)
);

-- 3. 订单商品明细表（联合主键：order_id + order_item_id）
CREATE TABLE order_items (
    order_id            TEXT NOT NULL,
    order_item_id       INTEGER NOT NULL,
    product_id          TEXT NOT NULL,
    seller_id           TEXT NOT NULL,
    shipping_limit_date TEXT,
    price               REAL NOT NULL,
    freight_value       REAL NOT NULL,
    PRIMARY KEY (order_id, order_item_id),
    FOREIGN KEY (order_id) REFERENCES orders(order_id)
);

-- 4. 订单支付明细表（一笔订单可有多笔/多种支付方式）
CREATE TABLE order_payments (
    order_id             TEXT NOT NULL,
    payment_sequential   INTEGER NOT NULL,
    payment_type         TEXT NOT NULL,
    payment_installments INTEGER,
    payment_value        REAL NOT NULL,
    PRIMARY KEY (order_id, payment_sequential),
    FOREIGN KEY (order_id) REFERENCES orders(order_id)
);

-- 5. 订单评价表（保留完整原始记录；存在一单多评及多单共享 review_id 情况）
CREATE TABLE order_reviews (
    review_pk               INTEGER PRIMARY KEY AUTOINCREMENT,
    review_id               TEXT NOT NULL,
    order_id                TEXT NOT NULL,
    review_score            INTEGER NOT NULL,
    review_comment_title    TEXT,
    review_comment_message  TEXT,
    review_creation_date    TEXT,
    review_answer_timestamp TEXT,
    FOREIGN KEY (order_id) REFERENCES orders(order_id)
);

-- 6. 商品维度表（附带清洗后的英文品类与中文业务大类）
CREATE TABLE products (
    product_id                 TEXT PRIMARY KEY,
    product_category_name      TEXT,
    product_category_en        TEXT,
    product_category_cn        TEXT,
    product_name_lenght        REAL,
    product_description_lenght REAL,
    product_photos_qty         REAL,
    product_weight_g           REAL,
    product_length_cm          REAL,
    product_height_cm          REAL,
    product_width_cm           REAL
);

-- 7. 卖家维度表
CREATE TABLE sellers (
    seller_id              TEXT PRIMARY KEY,
    seller_zip_code_prefix TEXT,
    seller_city            TEXT,
    seller_state           TEXT
);

-- 8. 类目葡英中映射表
CREATE TABLE category_translation (
    product_category_name         TEXT PRIMARY KEY,
    product_category_name_english TEXT NOT NULL,
    product_category_name_chinese TEXT NOT NULL
);

-- 9. 地理邮编聚合维度表（由原始 100 万行按邮编前缀取中位数经纬度聚合去重）
CREATE TABLE dim_geolocation (
    geolocation_zip_code_prefix TEXT PRIMARY KEY,
    geolocation_lat             REAL,
    geolocation_lng             REAL,
    geolocation_city            TEXT,
    geolocation_state           TEXT
);

-- ============================================================================
-- 索引构建（加速多表 JOIN、时间范围筛选与窗口函数排序）
-- ============================================================================
CREATE INDEX idx_customers_unique_id   ON customers(customer_unique_id);
CREATE INDEX idx_customers_state       ON customers(customer_state);

CREATE INDEX idx_orders_customer_id    ON orders(customer_id);
CREATE INDEX idx_orders_status         ON orders(order_status);
CREATE INDEX idx_orders_purchase_ts    ON orders(order_purchase_timestamp);

CREATE INDEX idx_items_order_id        ON order_items(order_id);
CREATE INDEX idx_items_product_id      ON order_items(product_id);
CREATE INDEX idx_items_seller_id       ON order_items(seller_id);

CREATE INDEX idx_payments_order_id     ON order_payments(order_id);
CREATE INDEX idx_payments_type         ON order_payments(payment_type);

CREATE INDEX idx_reviews_order_id      ON order_reviews(order_id);
CREATE INDEX idx_reviews_score         ON order_reviews(review_score);

CREATE INDEX idx_products_cat_en       ON products(product_category_en);
CREATE INDEX idx_sellers_state         ON sellers(seller_state);

-- ============================================================================
-- DWD 订单粒度核心分析宽表视图 (v_order_master)
-- 口径说明：
--   1. 一行代表一笔唯一订单 (order_id)，关联真实用户 customer_unique_id；
--   2. 商品金额(items_price)、运费(freight_total)与实付金额(payment_total)分列保留；
--   3. 若同一订单存在多条评价，按 review_creation_date DESC 取最新评价；
--   4. 延迟天数 delivery_delay_days = 实际签收日 - 预计送达日（正数=超时延迟，负数=提前送达）。
-- ============================================================================
CREATE VIEW v_order_master AS
WITH item_ranked AS (
    SELECT
        oi.order_id,
        oi.order_item_id,
        oi.product_id,
        oi.seller_id,
        oi.price,
        oi.freight_value,
        p.product_category_en,
        p.product_category_cn,
        s.seller_state,
        p.product_weight_g,
        p.product_photos_qty,
        p.product_description_lenght,
        ROW_NUMBER() OVER (
            PARTITION BY oi.order_id
            ORDER BY oi.price DESC, oi.order_item_id ASC
        ) AS item_rn
    FROM order_items oi
    LEFT JOIN products p ON oi.product_id = p.product_id
    LEFT JOIN sellers s  ON oi.seller_id  = s.seller_id
),
item_agg AS (
    SELECT
        order_id,
        COUNT(*) AS item_count,
        COUNT(DISTINCT product_id) AS distinct_sku_count,
        COUNT(DISTINCT seller_id) AS seller_count,
        ROUND(SUM(price), 2) AS items_price,
        ROUND(SUM(freight_value), 2) AS freight_total,
        ROUND(SUM(price + freight_value), 2) AS order_gmv,
        -- 取单价最高的商品作为订单主品类与主卖家
        MAX(CASE WHEN item_rn = 1 THEN product_category_en END) AS primary_category_en,
        MAX(CASE WHEN item_rn = 1 THEN product_category_cn END) AS primary_category_cn,
        MAX(CASE WHEN item_rn = 1 THEN seller_state END) AS primary_seller_state,
        AVG(product_weight_g) AS avg_product_weight_g,
        AVG(product_photos_qty) AS avg_product_photos_qty,
        AVG(product_description_lenght) AS avg_product_desc_len
    FROM item_ranked
    GROUP BY order_id
),
pay_agg AS (
    SELECT
        order_id,
        COUNT(*) AS payment_count,
        MAX(payment_installments) AS max_installments,
        ROUND(SUM(payment_value), 2) AS payment_total,
        GROUP_CONCAT(DISTINCT payment_type) AS payment_types
    FROM order_payments
    GROUP BY order_id
),
latest_review AS (
    SELECT
        order_id,
        review_id,
        review_score,
        review_comment_title,
        review_comment_message,
        review_creation_date,
        ROW_NUMBER() OVER (
            PARTITION BY order_id
            ORDER BY review_creation_date DESC, review_pk DESC
        ) AS rn
    FROM order_reviews
)
SELECT
    o.order_id,
    o.customer_id,
    c.customer_unique_id,
    c.customer_city,
    c.customer_state,
    o.order_status,
    o.order_purchase_timestamp,
    SUBSTR(o.order_purchase_timestamp, 1, 7) AS order_month,
    o.order_approved_at,
    o.order_delivered_carrier_date,
    o.order_delivered_customer_date,
    o.order_estimated_delivery_date,
    -- 履约时效指标（单位：天）
    CASE
        WHEN o.order_delivered_customer_date IS NOT NULL AND o.order_purchase_timestamp IS NOT NULL
        THEN ROUND(JULIANDAY(o.order_delivered_customer_date) - JULIANDAY(o.order_purchase_timestamp), 2)
    END AS actual_delivery_days,
    CASE
        WHEN o.order_estimated_delivery_date IS NOT NULL AND o.order_purchase_timestamp IS NOT NULL
        THEN ROUND(JULIANDAY(o.order_estimated_delivery_date) - JULIANDAY(o.order_purchase_timestamp), 2)
    END AS estimated_delivery_days,
    CASE
        WHEN o.order_delivered_customer_date IS NOT NULL AND o.order_estimated_delivery_date IS NOT NULL
        THEN ROUND(JULIANDAY(o.order_delivered_customer_date) - JULIANDAY(o.order_estimated_delivery_date), 2)
    END AS delivery_delay_days,
    CASE
        WHEN o.order_delivered_customer_date IS NOT NULL AND o.order_estimated_delivery_date IS NOT NULL
             AND JULIANDAY(o.order_delivered_customer_date) > JULIANDAY(o.order_estimated_delivery_date)
        THEN 1 ELSE 0
    END AS is_delayed,
    -- 商品与支付聚合
    COALESCE(ia.item_count, 0) AS item_count,
    COALESCE(ia.distinct_sku_count, 0) AS distinct_sku_count,
    COALESCE(ia.seller_count, 0) AS seller_count,
    COALESCE(ia.items_price, 0.0) AS items_price,
    COALESCE(ia.freight_total, 0.0) AS freight_total,
    COALESCE(ia.order_gmv, 0.0) AS order_gmv,
    CASE
        WHEN COALESCE(ia.order_gmv, 0) > 0
        THEN ROUND(ia.freight_total * 1.0 / ia.order_gmv, 4)
    END AS freight_ratio,
    ia.primary_category_en,
    ia.primary_category_cn,
    ia.primary_seller_state,
    CASE
        WHEN ia.primary_seller_state IS NOT NULL AND c.customer_state IS NOT NULL
             AND ia.primary_seller_state != c.customer_state
        THEN 1 ELSE 0
    END AS is_cross_state,
    ia.avg_product_weight_g,
    ia.avg_product_photos_qty,
    ia.avg_product_desc_len,
    COALESCE(pa.payment_total, 0.0) AS payment_total,
    COALESCE(pa.max_installments, 0) AS max_installments,
    pa.payment_types,
    -- 评价信息
    lr.review_id,
    lr.review_score,
    CASE WHEN lr.review_score IN (1, 2) THEN 1 ELSE 0 END AS is_bad_review,
    lr.review_comment_title,
    lr.review_comment_message,
    CASE
        WHEN lr.review_comment_message IS NOT NULL AND TRIM(lr.review_comment_message) != ''
        THEN 1 ELSE 0
    END AS has_review_text,
    lr.review_creation_date
FROM orders o
LEFT JOIN customers c      ON o.customer_id = c.customer_id
LEFT JOIN item_agg ia      ON o.order_id = ia.order_id
LEFT JOIN pay_agg pa       ON o.order_id = pa.order_id
LEFT JOIN latest_review lr ON o.order_id = lr.order_id AND lr.rn = 1;
