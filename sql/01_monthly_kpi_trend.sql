-- ============================================================================
-- SQL 01: 月度核心经营大盘趋势、环比 (MoM) 与同比 (YoY) 拆解
-- 口径说明：
--   1. 仅统计完整自然月窗口 (2017-01 ~ 2018-08)，剔除头尾数据残缺月；
--   2. 有效 GMV 与履约指标基于已妥投订单 (order_status = 'delivered')；
--   3. 使用窗口函数 LAG(col, 1) 与 LAG(col, 12) 计算月环比与年同比。
-- ============================================================================
WITH monthly_base AS (
    SELECT
        order_month,
        COUNT(*) AS total_orders,
        SUM(CASE WHEN order_status = 'delivered' THEN 1 ELSE 0 END) AS delivered_orders,
        SUM(CASE WHEN order_status IN ('canceled', 'unavailable') THEN 1 ELSE 0 END) AS failed_orders,
        COUNT(DISTINCT CASE WHEN order_status = 'delivered' THEN customer_unique_id END) AS active_buyers,
        ROUND(SUM(CASE WHEN order_status = 'delivered' THEN order_gmv ELSE 0 END), 2) AS gmv,
        ROUND(SUM(CASE WHEN order_status = 'delivered' THEN items_price ELSE 0 END), 2) AS product_gmv,
        ROUND(SUM(CASE WHEN order_status = 'delivered' THEN freight_total ELSE 0 END), 2) AS freight_gmv,
        ROUND(
            SUM(CASE WHEN order_status = 'delivered' THEN order_gmv ELSE 0 END) * 1.0
            / NULLIF(SUM(CASE WHEN order_status = 'delivered' THEN 1 ELSE 0 END), 0),
            2
        ) AS aov,
        ROUND(
            SUM(CASE WHEN order_status = 'delivered' AND is_delayed = 1 THEN 1 ELSE 0 END) * 100.0
            / NULLIF(SUM(CASE WHEN order_status = 'delivered' AND delivery_delay_days IS NOT NULL THEN 1 ELSE 0 END), 0),
            2
        ) AS delay_rate_pct,
        ROUND(
            SUM(CASE WHEN order_status = 'delivered' AND is_bad_review = 1 THEN 1 ELSE 0 END) * 100.0
            / NULLIF(SUM(CASE WHEN order_status = 'delivered' AND review_score IS NOT NULL THEN 1 ELSE 0 END), 0),
            2
        ) AS bad_review_rate_pct,
        ROUND(AVG(CASE WHEN order_status = 'delivered' THEN review_score END), 3) AS avg_review_score
    FROM v_order_master
    WHERE order_month BETWEEN '2017-01' AND '2018-08'
    GROUP BY order_month
)
SELECT
    order_month,
    total_orders,
    delivered_orders,
    ROUND(failed_orders * 100.0 / NULLIF(total_orders, 0), 2) AS cancel_unavail_rate_pct,
    active_buyers,
    gmv,
    aov,
    ROUND(
        (gmv - LAG(gmv, 1) OVER (ORDER BY order_month)) * 100.0
        / NULLIF(LAG(gmv, 1) OVER (ORDER BY order_month), 0),
        2
    ) AS gmv_mom_pct,
    ROUND(
        (gmv - LAG(gmv, 12) OVER (ORDER BY order_month)) * 100.0
        / NULLIF(LAG(gmv, 12) OVER (ORDER BY order_month), 0),
        2
    ) AS gmv_yoy_pct,
    delay_rate_pct,
    bad_review_rate_pct,
    avg_review_score,
    ROUND(SUM(gmv) OVER (ORDER BY order_month), 2) AS cumulative_gmv
FROM monthly_base
ORDER BY order_month;
