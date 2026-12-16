"""
Step 2: 执行 6 组核心业务 SQL 分析脚本并导出结构化结果表
=========================================================
功能：
读取 sql/ 目录下 01~06 标准 SQL 文件，在 data/processed/olist_dw.db 上依次执行，
将每张业务分析表导出至 results/sql_*.csv，并打印核心商业洞察摘要。
"""

import sqlite3
import time
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "data" / "processed" / "olist_dw.db"
SQL_DIR = PROJECT_ROOT / "sql"
RESULTS_DIR = PROJECT_ROOT / "results"

SQL_JOBS = [
    ("01_monthly_kpi_trend.sql", "sql_01_monthly_kpi.csv", "月度大盘 GMV/环比/同比/履约/差评趋势"),
    ("02_cohort_retention.sql", "sql_02_cohort_retention.csv", "首购月份 Cohort 留存与复购分析"),
    ("03_rfm_segmentation.sql", "sql_03_rfm_segments.csv", "业务校准 RFM 用户价值分层"),
    ("04_category_pareto_risk.sql", "sql_04_category_pareto.csv", "品类帕累托贡献与差评四象限"),
    ("05_delivery_sla_bad_review.sql", "sql_05_delivery_sla.csv", "物流履约 SLA 延迟分桶与差评跃升"),
    ("06_high_risk_sellers.sql", "sql_06_high_risk_sellers.csv", "腰头部高风险卖家监控预警名单"),
]


def run_all_sql() -> dict[str, pd.DataFrame]:
    if not DB_PATH.exists():
        raise FileNotFoundError(f"未找到数仓文件 {DB_PATH}，请先运行 src/step1_build_warehouse.py")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    outputs: dict[str, pd.DataFrame] = {}

    print("================ Step 2: 批量执行 6 组业务 SQL 分析 ================\n")
    try:
        for sql_file, out_csv, desc in SQL_JOBS:
            sql_path = SQL_DIR / sql_file
            query = sql_path.read_text(encoding="utf-8")
            t0 = time.perf_counter()
            df = pd.read_sql_query(query, conn)
            elapsed = time.perf_counter() - t0

            out_path = RESULTS_DIR / out_csv
            df.to_csv(out_path, index=False, encoding="utf-8-sig")
            outputs[sql_file] = df
            print(f"[OK] {sql_file:<32s} -> {len(df):>4d} 行 | {elapsed:.2f}s | {desc}")
    finally:
        conn.close()

    return outputs


def print_business_highlights(outputs: dict[str, pd.DataFrame]) -> None:
    print("\n================ 核心 SQL 业务洞察速览 ================")

    # 1. 月度大盘峰值与异常
    df1 = outputs["01_monthly_kpi_trend.sql"]
    peak_gmv = df1.loc[df1["gmv"].idxmax()]
    peak_delay = df1.loc[df1["delay_rate_pct"].idxmax()]
    print("\n[1] 月度大盘 (2017-01 ~ 2018-08)")
    print(
        f"  - GMV 峰值月：{peak_gmv['order_month']}（GMV={peak_gmv['gmv']:,.2f} BRL，订单={int(peak_gmv['delivered_orders']):,}，环比 +{peak_gmv['gmv_mom_pct']}%）"
    )
    print(
        f"  - 履约/差评危机峰值月：{peak_delay['order_month']}（延迟率飙升至 {peak_delay['delay_rate_pct']}%，同期差评率同步跳升至 {peak_delay['bad_review_rate_pct']}%！）"
    )

    # 2. Cohort 留存
    df2 = outputs["02_cohort_retention.sql"]
    mature_cohorts = df2[df2["cohort_month"] <= "2018-05"]
    print("\n[2] Cohort 留存与复购（2017-01 ~ 2018-05 成熟批次均值）")
    print(
        f"  - 次月留存率(M+1) 均值：{mature_cohorts['m1_retention_pct'].mean():.2f}% | "
        f"全周期累计复购率均值：{mature_cohorts['ever_repurchase_rate_pct'].mean():.2f}%"
    )

    # 3. RFM 分层
    df3 = outputs["03_rfm_segmentation.sql"]
    print("\n[3] 业务校准 RFM 用户价值分层：")
    print(
        df3[
            ["rfm_segment", "user_count", "user_share_pct", "gmv_share_pct", "avg_monetary", "bad_review_user_pct"]
        ].to_string(index=False)
    )

    # 4. 品类帕累托
    df4 = outputs["04_category_pareto_risk.sql"]
    core_80_n = int((df4["cum_gmv_share_pct"] <= 80.0).sum()) + 1
    top_risk = df4[df4["risk_quadrant"].str.startswith("核心高危")].head(8)
    print(f"\n[4] 品类帕累托：全平台 {len(df4)} 个品类中，前 {core_80_n} 个品类贡献了 80%+ GMV；核心高危品类 Top 8：")
    print(
        top_risk[
            ["gmv_rank", "category_cn", "delivered_orders", "gmv", "delay_rate_pct", "bad_review_rate_pct"]
        ].to_string(index=False)
    )

    # 5. 物流履约 SLA 分桶
    df5 = outputs["05_delivery_sla_bad_review.sql"]
    print("\n[5] 物流履约 SLA 延迟分桶 × 差评率阶梯跃升：")
    print(
        df5[
            ["sla_bucket", "order_count", "order_share_pct", "bad_review_rate_pct", "share_of_all_bad_reviews_pct", "avg_review_score"]
        ].to_string(index=False)
    )

    # 6. 高风险卖家预警
    df6 = outputs["06_high_risk_sellers.sql"]
    red_cnt = int((df6["alert_level"].str.startswith("红牌")).sum())
    yellow_cnt = int((df6["alert_level"].str.startswith("黄牌")).sum())
    print(f"\n[6] 腰头部卖家预警（共 {len(df6)} 家 >=50 单卖家）：红牌 {red_cnt} 家 | 黄牌 {yellow_cnt} 家；Top 8 风险卖家：")
    print(
        df6.head(8)[
            ["risk_rank", "seller_id", "seller_state", "delivered_orders", "seller_gmv", "delay_rate_pct", "bad_review_rate_pct", "alert_level"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    results = run_all_sql()
    print_business_highlights(results)
