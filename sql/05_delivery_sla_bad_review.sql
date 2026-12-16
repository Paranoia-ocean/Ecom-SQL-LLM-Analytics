-- ============================================================================
-- SQL 05: 物流履约 SLA 延迟分桶 × 差评率阶梯跃升分析
-- 口径说明：
--   1. delivery_delay_days = 实际签收日 - 预计送达日（负值=提前送达，正值=超时延迟）；
--   2. 构造 8 档精细履约分桶，观测差评率在“超时第 1 天”与“超时 >7 天”处的断崖跃升；
--   3. 为 Step 3 的 Logistic 回归拐点建模与履约 SLA 补偿策略提供直接数据支撑。
-- ============================================================================
WITH sla_bucketed AS (
    SELECT
        order_id,
        order_gmv,
        actual_delivery_days,
        delivery_delay_days,
        review_score,
        is_bad_review,
        CASE
            WHEN delivery_delay_days <= -14 THEN 1
            WHEN delivery_delay_days <= -7  THEN 2
            WHEN delivery_delay_days <= 0   THEN 3
            WHEN delivery_delay_days <= 3   THEN 4
            WHEN delivery_delay_days <= 7   THEN 5
            WHEN delivery_delay_days <= 14  THEN 6
            WHEN delivery_delay_days <= 30  THEN 7
            ELSE 8
        END AS bucket_order,
        CASE
            WHEN delivery_delay_days <= -14 THEN '1_提前14天以上'
            WHEN delivery_delay_days <= -7  THEN '2_提前7至14天'
            WHEN delivery_delay_days <= 0   THEN '3_提前0至7天(准时)'
            WHEN delivery_delay_days <= 3   THEN '4_超时1至3天'
            WHEN delivery_delay_days <= 7   THEN '5_超时4至7天'
            WHEN delivery_delay_days <= 14  THEN '6_超时8至14天'
            WHEN delivery_delay_days <= 30  THEN '7_超时15至30天'
            ELSE                                 '8_超时30天以上'
        END AS sla_bucket
    FROM v_order_master
    WHERE order_status = 'delivered'
      AND delivery_delay_days IS NOT NULL
      AND review_score IS NOT NULL
)
SELECT
    bucket_order,
    sla_bucket,
    COUNT(*) AS order_count,
    ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER (), 2) AS order_share_pct,
    ROUND(SUM(order_gmv), 2) AS gmv,
    ROUND(AVG(actual_delivery_days), 2) AS avg_actual_days,
    ROUND(AVG(delivery_delay_days), 2) AS avg_delay_days,
    SUM(is_bad_review) AS bad_review_orders,
    ROUND(SUM(is_bad_review) * 100.0 / COUNT(*), 2) AS bad_review_rate_pct,
    ROUND(SUM(is_bad_review) * 100.0 / SUM(SUM(is_bad_review)) OVER (), 2) AS share_of_all_bad_reviews_pct,
    ROUND(AVG(review_score), 3) AS avg_review_score
FROM sla_bucketed
GROUP BY bucket_order, sla_bucket
ORDER BY bucket_order;
