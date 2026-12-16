-- ============================================================================
-- SQL 03: 基于业务校准规则的 RFM 用户价值分层（解决 97% 单次购买导致 NTILE 失真问题）
-- 口径说明：
--   1. 分析基准日固定为数据完整窗口期末 '2018-09-01'，仅计已妥投订单；
--   2. 传统机械 NTILE(5) 对 F（频次）失效（因 96.9% 用户 F=1，强行分箱会把 F=1 拆到不同层级）；
--   3. 业务校准分层规则：
--        - R（近度）：以活跃窗口中位数 180 天为界（<=180天为近期活跃，>180天为沉睡/流失风险）；
--        - F（频次）：严格以 F>=2（已复购）vs F=1（单次首购）切分；
--        - M（金额）：以用户总消费 P75（约 175 BRL）划分高价值 vs 普通价值；
--   4. 输出各分层人数占比、GMV 贡献占比、客单价与历史差评率，直接对接差异化运营动作。
-- ============================================================================
WITH user_rfm AS (
    SELECT
        customer_unique_id,
        CAST(JULIANDAY('2018-09-01') - JULIANDAY(MAX(order_purchase_timestamp)) AS INTEGER) AS recency_days,
        COUNT(DISTINCT order_id) AS frequency,
        ROUND(SUM(order_gmv), 2) AS monetary,
        MAX(is_bad_review) AS ever_had_bad_review,
        AVG(review_score) AS avg_review_score
    FROM v_order_master
    WHERE order_status = 'delivered'
      AND order_purchase_timestamp < '2018-09-01'
    GROUP BY customer_unique_id
),
rfm_threshold AS (
    -- 使用窗口函数 NTILE(4) 客观定位消费额 P75 阈值，避免硬编码拍脑袋
    SELECT
        u.*,
        NTILE(4) OVER (ORDER BY monetary ASC) AS m_quartile
    FROM user_rfm u
),
rfm_labeled AS (
    SELECT
        customer_unique_id,
        recency_days,
        frequency,
        monetary,
        ever_had_bad_review,
        avg_review_score,
        CASE
            WHEN frequency >= 2 AND recency_days <= 180 AND m_quartile = 4 THEN '1_高价值核心复购客'
            WHEN frequency >= 2 AND recency_days <= 180                    THEN '2_近期活跃复购客'
            WHEN frequency >= 2 AND recency_days >  180                    THEN '3_沉睡复购召回客'
            WHEN frequency =  1 AND recency_days <= 180 AND m_quartile = 4 THEN '4_近期高客单潜力新客'
            WHEN frequency =  1 AND recency_days <= 180                    THEN '5_近期普通新客'
            WHEN frequency =  1 AND recency_days >  180 AND m_quartile = 4 THEN '6_历史高客单流失客'
            ELSE                                                                '7_历史低价值沉睡客'
        END AS rfm_segment
    FROM rfm_threshold
),
segment_agg AS (
    SELECT
        rfm_segment,
        COUNT(*) AS user_count,
        ROUND(SUM(monetary), 2) AS total_gmv,
        ROUND(AVG(recency_days), 1) AS avg_recency_days,
        ROUND(AVG(frequency), 2) AS avg_frequency,
        ROUND(AVG(monetary), 2) AS avg_monetary,
        ROUND(AVG(ever_had_bad_review) * 100.0, 2) AS bad_review_user_pct,
        ROUND(AVG(avg_review_score), 3) AS avg_review_score
    FROM rfm_labeled
    GROUP BY rfm_segment
)
SELECT
    rfm_segment,
    user_count,
    ROUND(user_count * 100.0 / SUM(user_count) OVER (), 2) AS user_share_pct,
    total_gmv,
    ROUND(total_gmv * 100.0 / SUM(total_gmv) OVER (), 2) AS gmv_share_pct,
    avg_recency_days,
    avg_frequency,
    avg_monetary,
    bad_review_user_pct,
    avg_review_score
FROM segment_agg
ORDER BY rfm_segment;
