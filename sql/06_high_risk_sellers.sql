-- ============================================================================
-- SQL 06: 头部/腰部高风险卖家监控预警名单（订单量 >= 50 笔）
-- 口径说明：
--   1. 按卖家聚合已妥投订单量、GMV、延迟率、差评率与平均评分（避免小样本噪声，门槛 >= 50 单）；
--   2. 使用窗口函数计算全平台腰头部卖家差评率分位数 PERCENT_RANK()；
--   3. 标记红牌（差评率 >= 20%）与黄牌（差评率 15%~20%）治理对象，便于平台运营精准约谈。
-- ============================================================================
WITH seller_orders AS (
    SELECT DISTINCT
        oi.seller_id,
        s.seller_city,
        s.seller_state,
        vm.order_id,
        vm.order_gmv,
        vm.is_delayed,
        vm.delivery_delay_days,
        vm.review_score,
        vm.is_bad_review
    FROM order_items oi
    JOIN v_order_master vm ON oi.order_id = vm.order_id
    LEFT JOIN sellers s    ON oi.seller_id = s.seller_id
    WHERE vm.order_status = 'delivered'
),
seller_kpi AS (
    SELECT
        seller_id,
        seller_city,
        seller_state,
        COUNT(*) AS delivered_orders,
        ROUND(SUM(order_gmv), 2) AS seller_gmv,
        ROUND(AVG(order_gmv), 2) AS avg_order_value,
        ROUND(
            SUM(CASE WHEN is_delayed = 1 THEN 1 ELSE 0 END) * 100.0
            / NULLIF(SUM(CASE WHEN delivery_delay_days IS NOT NULL THEN 1 ELSE 0 END), 0),
            2
        ) AS delay_rate_pct,
        SUM(CASE WHEN is_bad_review = 1 THEN 1 ELSE 0 END) AS bad_review_orders,
        ROUND(
            SUM(CASE WHEN is_bad_review = 1 THEN 1 ELSE 0 END) * 100.0
            / NULLIF(SUM(CASE WHEN review_score IS NOT NULL THEN 1 ELSE 0 END), 0),
            2
        ) AS bad_review_rate_pct,
        ROUND(AVG(review_score), 3) AS avg_review_score
    FROM seller_orders
    GROUP BY seller_id, seller_city, seller_state
    HAVING COUNT(*) >= 50
),
seller_ranked AS (
    SELECT
        *,
        ROUND(PERCENT_RANK() OVER (ORDER BY bad_review_rate_pct ASC) * 100.0, 1) AS bad_rate_percentile,
        RANK() OVER (ORDER BY bad_review_rate_pct DESC, bad_review_orders DESC) AS risk_rank
    FROM seller_kpi
)
SELECT
    risk_rank,
    seller_id,
    seller_city,
    seller_state,
    delivered_orders,
    seller_gmv,
    avg_order_value,
    delay_rate_pct,
    bad_review_orders,
    bad_review_rate_pct,
    avg_review_score,
    bad_rate_percentile,
    CASE
        WHEN bad_review_rate_pct >= 20.0 THEN '红牌高危(差评率>=20%)'
        WHEN bad_review_rate_pct >= 15.0 THEN '黄牌预警(差评率15%~20%)'
        ELSE                                  '正常运营'
    END AS alert_level
FROM seller_ranked
ORDER BY risk_rank;
