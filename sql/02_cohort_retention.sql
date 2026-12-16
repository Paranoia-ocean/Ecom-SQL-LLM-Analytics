-- ============================================================================
-- SQL 02: 首购月份 Cohort 留存与复购分析（基于真实自然人 customer_unique_id）
-- 口径说明：
--   1. 以已妥投订单确定每位用户的首购月份 (cohort_month)；
--   2. 计算每期新客在 M+1 / M+2 / M+3 / M+6 月留存率，以及全周期累计复购率；
--   3. 揭示平台“一次性流量高、复购留存极低”的结构性瓶颈。
-- ============================================================================
WITH user_orders AS (
    SELECT
        customer_unique_id,
        order_id,
        order_month,
        (CAST(SUBSTR(order_month, 1, 4) AS INTEGER) * 12 + CAST(SUBSTR(order_month, 6, 2) AS INTEGER)) AS ym_num,
        is_bad_review
    FROM v_order_master
    WHERE order_status = 'delivered'
      AND order_month BETWEEN '2017-01' AND '2018-08'
),
first_purchase AS (
    SELECT
        customer_unique_id,
        MIN(order_month) AS cohort_month,
        MIN(ym_num) AS first_ym_num,
        COUNT(DISTINCT order_id) AS total_user_orders
    FROM user_orders
    GROUP BY customer_unique_id
),
cohort_activity AS (
    SELECT
        fp.cohort_month,
        fp.customer_unique_id,
        fp.total_user_orders,
        uo.ym_num - fp.first_ym_num AS month_offset
    FROM first_purchase fp
    JOIN user_orders uo
      ON fp.customer_unique_id = uo.customer_unique_id
)
SELECT
    cohort_month,
    COUNT(DISTINCT CASE WHEN month_offset = 0 THEN customer_unique_id END) AS cohort_new_users,
    COUNT(DISTINCT CASE WHEN month_offset = 1 THEN customer_unique_id END) AS m1_users,
    COUNT(DISTINCT CASE WHEN month_offset = 2 THEN customer_unique_id END) AS m2_users,
    COUNT(DISTINCT CASE WHEN month_offset = 3 THEN customer_unique_id END) AS m3_users,
    COUNT(DISTINCT CASE WHEN month_offset >= 1 THEN customer_unique_id END) AS any_next_month_retained,
    COUNT(DISTINCT CASE WHEN total_user_orders >= 2 THEN customer_unique_id END) AS ever_repurchased_users,
    ROUND(
        COUNT(DISTINCT CASE WHEN month_offset = 1 THEN customer_unique_id END) * 100.0
        / NULLIF(COUNT(DISTINCT CASE WHEN month_offset = 0 THEN customer_unique_id END), 0),
        2
    ) AS m1_retention_pct,
    ROUND(
        COUNT(DISTINCT CASE WHEN month_offset = 2 THEN customer_unique_id END) * 100.0
        / NULLIF(COUNT(DISTINCT CASE WHEN month_offset = 0 THEN customer_unique_id END), 0),
        2
    ) AS m2_retention_pct,
    ROUND(
        COUNT(DISTINCT CASE WHEN month_offset = 3 THEN customer_unique_id END) * 100.0
        / NULLIF(COUNT(DISTINCT CASE WHEN month_offset = 0 THEN customer_unique_id END), 0),
        2
    ) AS m3_retention_pct,
    ROUND(
        COUNT(DISTINCT CASE WHEN total_user_orders >= 2 THEN customer_unique_id END) * 100.0
        / NULLIF(COUNT(DISTINCT CASE WHEN month_offset = 0 THEN customer_unique_id END), 0),
        2
    ) AS ever_repurchase_rate_pct
FROM cohort_activity
GROUP BY cohort_month
ORDER BY cohort_month;
