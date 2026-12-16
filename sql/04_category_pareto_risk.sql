-- ============================================================================
-- SQL 04: 品类帕累托贡献（80/20 法则）× 差评率四象限风险定位
-- 口径说明：
--   1. 按订单主品类汇总已妥投订单 GMV、订单量、均单价、运费占比、延迟率、差评率；
--   2. 利用窗口函数 SUM() OVER (ORDER BY gmv DESC) 计算累计 GMV 占比，识别核心 80% 贡献品类；
--   3. 结合大盘均值划分四象限，快速锁定“高GMV + 高差评率”优先治理品类。
-- ============================================================================
WITH cat_base AS (
    SELECT
        COALESCE(primary_category_en, 'unknown') AS category_en,
        COALESCE(primary_category_cn, '未知品类') AS category_cn,
        COUNT(*) AS delivered_orders,
        ROUND(SUM(order_gmv), 2) AS gmv,
        ROUND(AVG(order_gmv), 2) AS avg_order_value,
        ROUND(AVG(freight_ratio) * 100.0, 2) AS avg_freight_ratio_pct,
        ROUND(AVG(actual_delivery_days), 2) AS avg_delivery_days,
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
    FROM v_order_master
    WHERE order_status = 'delivered'
    GROUP BY COALESCE(primary_category_en, 'unknown'), COALESCE(primary_category_cn, '未知品类')
),
cat_ranked AS (
    SELECT
        ROW_NUMBER() OVER (ORDER BY gmv DESC) AS gmv_rank,
        *,
        ROUND(gmv * 100.0 / SUM(gmv) OVER (), 2) AS gmv_share_pct,
        ROUND(
            SUM(gmv) OVER (ORDER BY gmv DESC ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) * 100.0
            / SUM(gmv) OVER (),
            2
        ) AS cum_gmv_share_pct,
        ROUND(
            SUM(bad_review_orders) OVER () * 100.0 / NULLIF(SUM(delivered_orders) OVER (), 0),
            2
        ) AS platform_avg_bad_rate_pct
    FROM cat_base
)
SELECT
    gmv_rank,
    category_en,
    category_cn,
    delivered_orders,
    gmv,
    gmv_share_pct,
    cum_gmv_share_pct,
    avg_order_value,
    avg_freight_ratio_pct,
    avg_delivery_days,
    delay_rate_pct,
    bad_review_orders,
    bad_review_rate_pct,
    avg_review_score,
    CASE
        WHEN cum_gmv_share_pct <= 80.0 AND bad_review_rate_pct > platform_avg_bad_rate_pct THEN '核心高危品类(高GMV+高差评)'
        WHEN cum_gmv_share_pct <= 80.0                                                     THEN '核心健康品类(高GMV+低差评)'
        WHEN bad_review_rate_pct > platform_avg_bad_rate_pct                               THEN '长尾隐患品类(低GMV+高差评)'
        ELSE                                                                                    '长尾平稳品类(低GMV+低差评)'
    END AS risk_quadrant
FROM cat_ranked
ORDER BY gmv_rank;
