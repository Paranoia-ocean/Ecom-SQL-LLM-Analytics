"""
Step 3: Python 统计学深度归因与计量建模
========================================
发挥统计学方法论优势，超越“描述性画图”，从四个维度定量归因差评与复购流失：
1. 非参数分布差异检验（Mann-Whitney U + Rank-Biserial 效应量 r，避免大样本 p 值膨胀误导）
2. 多因素 Logistic 回归归因（statsmodels 给出 Odds Ratio、95% CI、VIF 共线性诊断与 ROC-AUC）
3. 物流延迟逐日边际拐点分析（Day -10 ~ Day +15 含 95% Wilson CI，定位 SLA 黄金干预窗口）
4. 首单体验 -> 后续复购率严格检验（控制右删失观察窗 >= 90 天，消除 RFM 多重曝光偏差）
"""

import math
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from statsmodels.stats.outliers_influence import variance_inflation_factor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "data" / "processed" / "olist_dw.db"
RESULTS_DIR = PROJECT_ROOT / "results"


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """计算二项比例的 95% Wilson 置信区间（小样本与极端比例下比 Wald 区间更稳健）。"""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)
    return (max(0.0, center - half), min(1.0, center + half))


def load_order_dataset() -> pd.DataFrame:
    """从 SQLite DWD 宽表视图加载已妥投且有评分的订单样本。"""
    conn = sqlite3.connect(DB_PATH)
    try:
        query = """
        SELECT
            order_id,
            customer_unique_id,
            customer_state,
            primary_seller_state,
            order_purchase_timestamp,
            order_month,
            actual_delivery_days,
            estimated_delivery_days,
            delivery_delay_days,
            is_delayed,
            item_count,
            distinct_sku_count,
            seller_count,
            items_price,
            freight_total,
            order_gmv,
            freight_ratio,
            is_cross_state,
            primary_category_en,
            primary_category_cn,
            avg_product_weight_g,
            avg_product_photos_qty,
            avg_product_desc_len,
            max_installments,
            review_score,
            is_bad_review,
            has_review_text
        FROM v_order_master
        WHERE order_status = 'delivered'
          AND review_score IS NOT NULL
          AND actual_delivery_days IS NOT NULL
          AND delivery_delay_days IS NOT NULL
          AND actual_delivery_days >= 0;
        """
        df = pd.read_sql_query(query, conn)
    finally:
        conn.close()

    # 衍生特征工程
    df["positive_delay_days"] = df["delivery_delay_days"].clip(lower=0, upper=60)
    df["is_multi_item"] = (df["item_count"] > 1).astype(int)
    df["is_multi_seller"] = (df["seller_count"] > 1).astype(int)
    df["log_order_gmv"] = np.log1p(df["order_gmv"].clip(lower=0))
    df["freight_ratio_10pct"] = df["freight_ratio"].fillna(0) * 10.0
    df["log_weight_kg"] = np.log1p((df["avg_product_weight_g"].fillna(df["avg_product_weight_g"].median()) / 1000.0).clip(lower=0))
    return df


def module1_nonparametric_tests(df: pd.DataFrame) -> pd.DataFrame:
    """模块一：差评组 vs 非差评组非参数分布检验（Mann-Whitney U + Rank-Biserial 效应量 r）。"""
    features = [
        ("delivery_delay_days", "履约延迟天数(负=提前)"),
        ("actual_delivery_days", "实际总物流天数"),
        ("item_count", "单笔商品件数"),
        ("order_gmv", "订单GMV(BRL)"),
        ("freight_ratio", "运费占比"),
        ("avg_product_weight_g", "商品均重(g)"),
        ("avg_product_photos_qty", "商品主图数量"),
        ("avg_product_desc_len", "商品详情描述字数"),
    ]

    bad = df[df["is_bad_review"] == 1]
    good = df[df["is_bad_review"] == 0]
    rows = []

    for col, cn_name in features:
        x_bad = bad[col].dropna().to_numpy()
        x_good = good[col].dropna().to_numpy()
        u_stat, p_val = stats.mannwhitneyu(x_bad, x_good, alternative="two-sided")
        # Rank-Biserial correlation r = 2U/(n1*n2) - 1, range [-1, 1]
        # 正值表示差评组数值系统性高于非差评组
        r_rb = (2.0 * u_stat) / (len(x_bad) * len(x_good)) - 1.0
        abs_r = abs(r_rb)
        if abs_r >= 0.30:
            effect_label = "大效应(强业务驱动)"
        elif abs_r >= 0.15:
            effect_label = "中等效应"
        elif abs_r >= 0.05:
            effect_label = "微弱效应"
        else:
            effect_label = "可忽略(仅大样本显著)"

        rows.append(
            {
                "feature": col,
                "feature_cn": cn_name,
                "bad_median": round(float(np.median(x_bad)), 3),
                "bad_iqr": round(float(np.percentile(x_bad, 75) - np.percentile(x_bad, 25)), 3),
                "good_median": round(float(np.median(x_good)), 3),
                "good_iqr": round(float(np.percentile(x_good, 75) - np.percentile(x_good, 25)), 3),
                "bad_mean": round(float(np.mean(x_bad)), 3),
                "good_mean": round(float(np.mean(x_good)), 3),
                "mann_whitney_p": float(p_val),
                "rank_biserial_r": round(float(r_rb), 4),
                "effect_size_level": effect_label,
            }
        )

    out_df = pd.DataFrame(rows)
    out_df.to_csv(RESULTS_DIR / "stat_01_mannwhitney_effects.csv", index=False, encoding="utf-8-sig")
    return out_df


def module2_logistic_regression(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """模块二：多因素 Logistic 回归差评风险归因 + VIF 共线性检验 + 测试集 ROC-AUC。"""
    feature_meta = [
        ("is_delayed", "是否超时延迟(0/1)"),
        ("positive_delay_days", "超时延迟天数(每多拖1天)"),
        ("actual_delivery_days", "实际总物流天数(每多1天)"),
        ("is_multi_item", "一单多件(item_count>1)"),
        ("is_multi_seller", "一单跨多卖家拆单"),
        ("is_cross_state", "跨州长途发货(0/1)"),
        ("log_order_gmv", "对数订单金额 ln(1+GMV)"),
        ("freight_ratio_10pct", "运费占比(每+10个百分点)"),
        ("avg_product_photos_qty", "商品详情主图数(每+1张)"),
    ]
    cols = [f[0] for f in feature_meta]
    cn_map = dict(feature_meta)

    model_df = df[cols + ["is_bad_review"]].dropna().copy()
    X = model_df[cols].astype(float)
    y = model_df["is_bad_review"].astype(int)

    # 计算 VIF 检验多重共线性
    X_const_full = sm.add_constant(X)
    vif_map = {}
    for idx, col in enumerate(X_const_full.columns):
        if col == "const":
            continue
        vif_map[col] = round(float(variance_inflation_factor(X_const_full.values, idx)), 3)

    # 全量拟合统计推断模型（获取精确 OR 与 95% CI）
    logit_model = sm.Logit(y, X_const_full).fit(disp=False, maxiter=100)
    params = logit_model.params
    conf = logit_model.conf_int()
    pvals = logit_model.pvalues
    bse = logit_model.bse
    zvals = logit_model.tvalues

    rows = []
    for var in params.index:
        coef = float(params[var])
        or_val = math.exp(coef)
        ci_low = math.exp(float(conf.loc[var, 0]))
        ci_high = math.exp(float(conf.loc[var, 1]))
        p = float(pvals[var])
        sig = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else "ns"))
        rows.append(
            {
                "variable": var,
                "variable_cn": "截距项(Intercept)" if var == "const" else cn_map[var],
                "coef": round(coef, 4),
                "std_err": round(float(bse[var]), 4),
                "z_stat": round(float(zvals[var]), 2),
                "p_value": p,
                "significance": sig,
                "odds_ratio": round(or_val, 4),
                "or_ci_low": round(ci_low, 4),
                "or_ci_high": round(ci_high, 4),
                "vif": vif_map.get(var, np.nan),
            }
        )

    res_df = pd.DataFrame(rows)
    res_df.to_csv(RESULTS_DIR / "stat_02_logit_or.csv", index=False, encoding="utf-8-sig")

    # 分层 80/20 评估测试集 ROC-AUC（检验样本外区分能力）
    X_train, X_test, y_train, y_test = train_test_split(
        X_const_full, y, test_size=0.2, random_state=42, stratify=y
    )
    eval_fit = sm.Logit(y_train, X_train).fit(disp=False, maxiter=100)
    y_prob = eval_fit.predict(X_test)
    test_auc = float(roc_auc_score(y_test, y_prob))

    metrics = {
        "n_samples": len(model_df),
        "bad_review_rate_pct": round(float(y.mean() * 100), 2),
        "mcfadden_pseudo_r2": round(float(logit_model.prsquared), 4),
        "test_roc_auc": round(test_auc, 4),
        "max_vif": round(max(vif_map.values()), 3),
    }
    pd.DataFrame([metrics]).to_csv(RESULTS_DIR / "stat_02_logit_summary.csv", index=False, encoding="utf-8-sig")
    return res_df, metrics


def module3_daily_delay_inflection(df: pd.DataFrame) -> pd.DataFrame:
    """模块三：履约延迟天数逐日边际拐点分析（Day -10 ~ Day +15 含 95% Wilson CI）。"""
    d = df.copy()
    # 向下/向零取整到整天：[-0.99, 0] 视为 0(准时当天), (0, 1] 视为 +1(超时第1天)
    d["delay_day_int"] = np.where(
        d["delivery_delay_days"] > 0,
        np.ceil(d["delivery_delay_days"]).astype(int),
        np.floor(d["delivery_delay_days"]).astype(int),
    )

    rows = []
    for day in range(-10, 16):
        sub = d[d["delay_day_int"] == day]
        n = len(sub)
        k = int(sub["is_bad_review"].sum())
        rate = k / n if n > 0 else 0.0
        lo, hi = wilson_ci(k, n)
        rows.append(
            {
                "delay_day": day,
                "order_count": n,
                "bad_review_orders": k,
                "bad_review_rate_pct": round(rate * 100, 2),
                "ci_low_pct": round(lo * 100, 2),
                "ci_high_pct": round(hi * 100, 2),
                "avg_review_score": round(float(sub["review_score"].mean()), 3) if n > 0 else np.nan,
            }
        )

    curve_df = pd.DataFrame(rows)
    curve_df["marginal_jump_pp"] = curve_df["bad_review_rate_pct"].diff().round(2)
    curve_df.to_csv(RESULTS_DIR / "stat_03_daily_delay_curve.csv", index=False, encoding="utf-8-sig")
    return curve_df


def module4_first_order_repurchase(df: pd.DataFrame) -> pd.DataFrame:
    """
    模块四：首单体验 -> 后续复购率严格检验（控制右删失观察窗 >= 90 天）。
    消除 RFM 统计中“买得越多越容易遇过一次差评”的多重曝光混淆！
    """
    conn = sqlite3.connect(DB_PATH)
    try:
        q = """
        WITH ordered AS (
            SELECT
                customer_unique_id,
                order_id,
                order_purchase_timestamp,
                is_delayed,
                is_bad_review,
                review_score,
                ROW_NUMBER() OVER (
                    PARTITION BY customer_unique_id
                    ORDER BY order_purchase_timestamp ASC, order_id ASC
                ) AS order_seq,
                COUNT(*) OVER (PARTITION BY customer_unique_id) AS total_delivered_orders
            FROM v_order_master
            WHERE order_status = 'delivered'
              AND order_purchase_timestamp < '2018-09-01'
        )
        SELECT
            customer_unique_id,
            order_purchase_timestamp AS first_order_ts,
            is_delayed AS first_is_delayed,
            is_bad_review AS first_is_bad_review,
            review_score AS first_review_score,
            CASE WHEN total_delivered_orders >= 2 THEN 1 ELSE 0 END AS has_repurchase
        FROM ordered
        WHERE order_seq = 1
          AND review_score IS NOT NULL
          -- 仅纳入 2018-05-31 及以前首购的用户，确保每人至少拥有 >= 90 天复购观察窗口（控制右删失）
          AND order_purchase_timestamp <= '2018-05-31 23:59:59';
        """
        first_df = pd.read_sql_query(q, conn)
    finally:
        conn.close()

    comparisons = [
        (
            "首单评分分组",
            "首单差评(1-2星)",
            first_df[first_df["first_is_bad_review"] == 1],
            "首单好评(4-5星)",
            first_df[first_df["first_review_score"].isin([4, 5])],
        ),
        (
            "首单履约分组",
            "首单物流延迟",
            first_df[first_df["first_is_delayed"] == 1],
            "首单准时/提前送达",
            first_df[first_df["first_is_delayed"] == 0],
        ),
        (
            "首单准时但差评(非物流差评)",
            "首单准时但差评",
            first_df[(first_df["first_is_delayed"] == 0) & (first_df["first_is_bad_review"] == 1)],
            "首单准时且好评",
            first_df[(first_df["first_is_delayed"] == 0) & (first_df["first_review_score"].isin([4, 5]))],
        ),
    ]

    rows = []
    for dim_name, treat_label, g_treat, ctrl_label, g_ctrl in comparisons:
        n1, k1 = len(g_treat), int(g_treat["has_repurchase"].sum())
        n0, k0 = len(g_ctrl), int(g_ctrl["has_repurchase"].sum())
        p1, p0 = k1 / n1, k0 / n0
        lo1, hi1 = wilson_ci(k1, n1)
        lo0, hi0 = wilson_ci(k0, n0)

        contingency = np.array([[k1, n1 - k1], [k0, n0 - k0]])
        chi2, p_val, _, _ = stats.chi2_contingency(contingency, correction=True)

        # Relative Risk (RR) = p1 / p0 & 95% Wald CI on log(RR)
        rr = p1 / p0 if p0 > 0 else np.nan
        se_log_rr = math.sqrt((1 - p1) / k1 + (1 - p0) / k0) if (k1 > 0 and k0 > 0) else np.nan
        rr_low = math.exp(math.log(rr) - 1.96 * se_log_rr)
        rr_high = math.exp(math.log(rr) + 1.96 * se_log_rr)

        rows.append(
            {
                "comparison_dim": dim_name,
                "treatment_group": treat_label,
                "treat_n": n1,
                "treat_repurchase_n": k1,
                "treat_rate_pct": round(p1 * 100, 3),
                "treat_ci_95": f"[{lo1*100:.2f}%, {hi1*100:.2f}%]",
                "control_group": ctrl_label,
                "ctrl_n": n0,
                "ctrl_repurchase_n": k0,
                "ctrl_rate_pct": round(p0 * 100, 3),
                "ctrl_ci_95": f"[{lo0*100:.2f}%, {hi0*100:.2f}%]",
                "relative_risk_rr": round(rr, 4),
                "rr_ci_95": f"[{rr_low:.3f}, {rr_high:.3f}]",
                "repurchase_drop_pct": round((1 - rr) * 100, 2),
                "chi2_stat": round(float(chi2), 3),
                "p_value": float(p_val),
            }
        )

    out_df = pd.DataFrame(rows)
    out_df.to_csv(RESULTS_DIR / "stat_04_first_order_repurchase.csv", index=False, encoding="utf-8-sig")
    return out_df


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df = load_order_dataset()
    print(f"================ Step 3: 统计学深度归因建模（有效样本 N = {len(df):,}）================\n")

    print("[1/4] Mann-Whitney U 非参数检验与 Rank-Biserial 效应量：")
    m1 = module1_nonparametric_tests(df)
    print(
        m1[
            ["feature_cn", "bad_median", "good_median", "rank_biserial_r", "effect_size_level"]
        ].to_string(index=False)
    )

    print("\n[2/4] 多因素 Logistic 回归（差评风险归因 Odds Ratio & VIF 共线性诊断）：")
    m2, metrics = module2_logistic_regression(df)
    print(
        f"  模型拟合指标：N={metrics['n_samples']:,} | McFadden Pseudo-R2={metrics['mcfadden_pseudo_r2']} "
        f"| 测试集 ROC-AUC={metrics['test_roc_auc']} | 最大 VIF={metrics['max_vif']} (<5 无共线性)"
    )
    print(
        m2[
            ["variable_cn", "coef", "odds_ratio", "or_ci_low", "or_ci_high", "significance", "vif"]
        ].to_string(index=False)
    )

    print("\n[3/4] 履约延迟逐日边际拐点（Day -3 ~ Day +10 核心区间）：")
    m3 = module3_daily_delay_inflection(df)
    print(
        m3[(m3["delay_day"] >= -3) & (m3["delay_day"] <= 10)][
            ["delay_day", "order_count", "bad_review_rate_pct", "ci_low_pct", "ci_high_pct", "marginal_jump_pp"]
        ].to_string(index=False)
    )

    print("\n[4/4] 首单体验 -> 后续复购率检验（严格控制 >=90 天右删失观察窗）：")
    m4 = module4_first_order_repurchase(df)
    print(
        m4[
            [
                "comparison_dim",
                "treat_rate_pct",
                "ctrl_rate_pct",
                "relative_risk_rr",
                "repurchase_drop_pct",
                "p_value",
            ]
        ].to_string(index=False)
    )
    print("\n[OK] Step 3 全部统计检验与回归表已导出至 results/stat_01~04_*.csv")


if __name__ == "__main__":
    main()
