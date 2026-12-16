"""
Step 5: 商业策略收益量化测算（事后分层加权 + MECE 挽回测算）与 5 张作品集级可视化图表
==================================================================================
核心亮点：
1. 事后分层加权反推大盘（Post-Stratification Weighting）：
   Step 4 采用等额分层抽样（每层 150 条）保证跨组检验功效；本步按全平台已妥投差评的真实三层权重
   反推全站 6 大差评根因的真实占比与对应订单量，规避抽样比例失真（经典统计学规范）。
2. MECE 商业收益量化测算（Business Impact Sizing）：
   针对三大核心抓手（48h 超时预警拦截、多件拆单分包提醒与出库复核、53 家红牌高危卖家品控整改）
   给出保守/基准情景下的差评压降单量、大盘差评率降幅、以及因首单履约改善挽回的复购 GMV 空间。
3. 输出 5 张 300 DPI 高信息密度中文图表至 results/charts/。
"""

import sqlite3
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "data" / "processed" / "olist_dw.db"
RESULTS_DIR = PROJECT_ROOT / "results"
CHARTS_DIR = RESULTS_DIR / "charts"

# 统一中文字体与现代商务排版风格
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["axes.edgecolor"] = "#CBD5E1"
plt.rcParams["axes.linewidth"] = 0.8

PALETTE = {
    "navy": "#1E3A5F",
    "blue": "#2563EB",
    "sky": "#0EA5E9",
    "teal": "#0D9488",
    "amber": "#D97706",
    "orange": "#EA580C",
    "red": "#DC2626",
    "rose": "#E11D48",
    "purple": "#7C3AED",
    "slate": "#64748B",
    "light_gray": "#F1F5F9",
}

CAUSE_ORDER = [
    ("DELIVERY_DELAY_OR_LOST", "物流超时/未收到/丢件", "#DC2626"),
    ("MISSING_OR_PARTIAL_ITEM", "少发漏发/拆单未齐", "#EA580C"),
    ("PRODUCT_QUALITY_DEFECT", "质量瑕疵/破损/假货", "#D97706"),
    ("WRONG_ITEM_OR_MISMATCH", "发错货/图文不符", "#7C3AED"),
    ("CUSTOMER_SERVICE_REFUND", "客服失联/售后退款难", "#2563EB"),
    ("OTHER_OR_UNCLEAR", "情绪宣泄/未明原因", "#94A3B8"),
]


def compute_business_impact() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """执行事后分层加权大盘反推 + 三大业务抓手 MECE 量化测算。"""
    conn = sqlite3.connect(DB_PATH)
    try:
        # 1. 获取全平台已妥投差评的真实三层体量（用于事后分层加权）
        q_pop = """
        SELECT
            CASE
                WHEN is_delayed = 1 THEN 'delayed_any'
                WHEN item_count > 1 THEN 'ontime_multi'
                ELSE 'ontime_single'
            END AS stratum,
            COUNT(*) AS bad_orders,
            ROUND(SUM(order_gmv), 2) AS bad_gmv
        FROM v_order_master
        WHERE order_status = 'delivered'
          AND review_score IS NOT NULL
          AND delivery_delay_days IS NOT NULL
          AND is_bad_review = 1
        GROUP BY 1;
        """
        pop_df = pd.read_sql_query(q_pop, conn)

        # 2. 获取全平台已妥投有评订单总数 & 均值 AOV & 重度延迟差评数 & 红牌卖家非延迟差评数（确保 MECE 不重算）
        q_meta = """
        SELECT
            COUNT(*) AS total_reviewed_delivered,
            SUM(is_bad_review) AS total_bad_orders,
            ROUND(AVG(order_gmv), 2) AS avg_order_gmv,
            SUM(CASE WHEN is_delayed = 1 AND delivery_delay_days > 3 THEN 1 ELSE 0 END) AS severe_delay_orders,
            SUM(CASE WHEN is_delayed = 1 AND delivery_delay_days > 3 AND is_bad_review = 1 THEN 1 ELSE 0 END) AS severe_delay_bad_orders,
            SUM(CASE WHEN is_delayed = 0 AND item_count > 1 AND is_bad_review = 1 THEN 1 ELSE 0 END) AS ontime_multi_bad_orders
        FROM v_order_master
        WHERE order_status = 'delivered'
          AND review_score IS NOT NULL
          AND delivery_delay_days IS NOT NULL;
        """
        meta = pd.read_sql_query(q_meta, conn).iloc[0].to_dict()

        # 3. 53 家红牌高危卖家在“准时单件”维度上的可独立治理差评（扣除延迟和多件拆单，做到严格 MECE！）
        q_red = """
        WITH seller_bad AS (
            SELECT
                oi.seller_id,
                COUNT(DISTINCT vm.order_id) AS n_orders,
                SUM(CASE WHEN vm.is_bad_review = 1 THEN 1 ELSE 0 END) * 1.0 / COUNT(DISTINCT vm.order_id) AS bad_rate
            FROM order_items oi
            JOIN v_order_master vm ON oi.order_id = vm.order_id
            WHERE vm.order_status = 'delivered' AND vm.review_score IS NOT NULL
            GROUP BY oi.seller_id
            HAVING COUNT(DISTINCT vm.order_id) >= 50 AND bad_rate >= 0.20
        )
        SELECT
            COUNT(DISTINCT vm.order_id) AS red_seller_ontime_single_orders,
            SUM(CASE WHEN vm.is_bad_review = 1 THEN 1 ELSE 0 END) AS red_seller_ontime_single_bad
        FROM (
            SELECT DISTINCT oi.order_id
            FROM order_items oi
            JOIN seller_bad sb ON oi.seller_id = sb.seller_id
        ) ro
        JOIN v_order_master vm ON ro.order_id = vm.order_id
        WHERE vm.order_status = 'delivered'
          AND vm.review_score IS NOT NULL
          AND vm.delivery_delay_days IS NOT NULL
          AND vm.is_delayed = 0
          AND vm.item_count = 1;
        """
        red_mece = pd.read_sql_query(q_red, conn).iloc[0].to_dict()
    finally:
        conn.close()

    # 事后分层加权反推全平台 6 大差评根因真实分布
    llm_stratum = pd.read_csv(RESULTS_DIR / "llm_01_root_cause_by_stratum.csv")
    pop_map = pop_df.set_index("stratum")["bad_orders"].to_dict()
    total_bad = int(meta["total_bad_orders"])

    weighted_rows = []
    for cause_code, cause_cn, _ in CAUSE_ORDER:
        est_orders = 0.0
        breakdown = {}
        for st in ["ontime_single", "ontime_multi", "delayed_any"]:
            share = float(
                llm_stratum[
                    (llm_stratum["stratum"] == st) & (llm_stratum["primary_root_cause"] == cause_code)
                ]["share_pct"].iloc[0]
            ) / 100.0
            st_est = pop_map.get(st, 0) * share
            est_orders += st_est
            breakdown[st] = round(st_est, 1)
        weighted_rows.append(
            {
                "primary_root_cause": cause_code,
                "cause_cn": cause_cn,
                "est_platform_bad_orders": round(est_orders, 0),
                "est_platform_share_pct": round(est_orders * 100.0 / total_bad, 2),
                "from_ontime_single": breakdown["ontime_single"],
                "from_ontime_multi": breakdown["ontime_multi"],
                "from_delayed_any": breakdown["delayed_any"],
            }
        )
    weighted_df = pd.DataFrame(weighted_rows).sort_values("est_platform_bad_orders", ascending=False)
    weighted_df.to_csv(RESULTS_DIR / "impact_01_weighted_root_causes.csv", index=False, encoding="utf-8-sig")

    # MECE 三大治理策略收益测算（全部基于真实基数 + 保守假设）
    total_orders = int(meta["total_reviewed_delivered"])
    baseline_bad_rate = total_bad / total_orders  # ~12.78%
    aov = float(meta["avg_order_gmv"])

    # Lever 1: 超时 48h 黄金窗口主动干预 + 干线异常分流（针对 >3 天重度延迟差评 3,629 笔）
    # 保守情景：通过预警转运 + 48h 发券安抚，将重度延迟差评压降 30%
    lever1_base = int(meta["severe_delay_bad_orders"])
    lever1_saved = round(lever1_base * 0.30)

    # Lever 2: 多件/跨卖家拆单分包裹强提醒 + 仓库扫码复核（针对准时多件差评中的 68% 少发漏发）
    # 保守情景：仅针对多件少发类差评（基数 * 68%），通过系统提示与出库校验压降 50%
    lever2_base = round(int(meta["ontime_multi_bad_orders"]) * 0.68)
    lever2_saved = round(lever2_base * 0.50)

    # Lever 3: 53 家红牌高危卖家品控与虚假签收专项整改（严格剔除延迟和多件，仅算其准时单件超额差评）
    # 基准线：将其准时单件差评率从当前水平向平台准时单件均值(9.2%)收敛 50%
    red_orders = int(red_mece["red_seller_ontime_single_orders"])
    red_bad = int(red_mece["red_seller_ontime_single_bad"])
    red_excess = max(0, red_bad - round(red_orders * 0.092))
    lever3_saved = round(red_excess * 0.50)

    total_saved = lever1_saved + lever2_saved + lever3_saved
    new_bad_orders = total_bad - total_saved
    new_bad_rate = new_bad_orders / total_orders

    # 复购挽回测算：基于 Step 3 结论，首单延迟导致复购率下跌 0.726 pp (3.523% -> 2.797%)
    # 若 30% 重度延迟订单(约 1,500 笔)提前预警并恢复准时/同等信任体验，预计挽回复购 GMV（按均值 AOV 测算）
    repaired_delay_orders = round(int(meta["severe_delay_orders"]) * 0.30)
    saved_repurchase_users = round(repaired_delay_orders * (0.03523 - 0.02797), 1)
    # 叠加直接减少的售后退款/赔付风险 GMV（按每笔挽回差评保守避免 35% 退款/客诉损失测算）
    saved_at_risk_gmv = round(total_saved * aov * 0.35 + saved_repurchase_users * aov, 2)

    sizing_rows = [
        {
            "lever": "1_48h超时预警与干线分流",
            "target_segment": "超时>3天重度延迟差评",
            "addressable_bad_orders": lever1_base,
            "conservative_reduction_pct": 30.0,
            "est_saved_bad_orders": lever1_saved,
            "bad_rate_drop_pp": round(lever1_saved * 100.0 / total_orders, 2),
            "key_action": "超时 Day+1~2 自动触发致歉短信+小额运费券，干线异常件优先转运",
        },
        {
            "lever": "2_拆单分包提醒与出库复核",
            "target_segment": "准时多件少发漏发差评(68%)",
            "addressable_bad_orders": lever2_base,
            "conservative_reduction_pct": 50.0,
            "est_saved_bad_orders": lever2_saved,
            "bad_rate_drop_pp": round(lever2_saved * 100.0 / total_orders, 2),
            "key_action": "订单页强提示分包物流单号 + 仓库多件扫码复核防漏发",
        },
        {
            "lever": "3_53家红牌卖家品控与防虚假签收",
            "target_segment": "红牌卖家准时单件超额差评(MECE去重)",
            "addressable_bad_orders": red_excess,
            "conservative_reduction_pct": 50.0,
            "est_saved_bad_orders": lever3_saved,
            "bad_rate_drop_pp": round(lever3_saved * 100.0 / total_orders, 2),
            "key_action": "红牌卖家约谈限流 + 签收核验防虚假妥投 + 详情页尺码/规格强制规范",
        },
        {
            "lever": "合计(MECE去重总收益)",
            "target_segment": f"大盘差评率 {baseline_bad_rate:.2%} -> {new_bad_rate:.2%}",
            "addressable_bad_orders": lever1_base + lever2_base + red_excess,
            "conservative_reduction_pct": round(total_saved * 100.0 / total_bad, 1),
            "est_saved_bad_orders": total_saved,
            "bad_rate_drop_pp": round(total_saved * 100.0 / total_orders, 2),
            "key_action": f"总计压降全平台 {total_saved:,} 笔差评(-{total_saved/total_bad:.1%})，预计保护高危/复购 GMV 约 {saved_at_risk_gmv:,.0f} BRL",
        },
    ]
    sizing_df = pd.DataFrame(sizing_rows)
    sizing_df.to_csv(RESULTS_DIR / "impact_02_business_sizing.csv", index=False, encoding="utf-8-sig")

    summary = {
        "total_orders": total_orders,
        "total_bad": total_bad,
        "baseline_bad_rate_pct": round(baseline_bad_rate * 100, 2),
        "new_bad_rate_pct": round(new_bad_rate * 100, 2),
        "total_saved_bad": total_saved,
        "relative_bad_drop_pct": round(total_saved * 100.0 / total_bad, 1),
        "saved_at_risk_gmv": saved_at_risk_gmv,
    }
    return weighted_df, sizing_df, summary


def plot_fig1_monthly_gmv_and_crisis() -> None:
    """图 1：月度 GMV 增长趋势 vs 2018-03 物流履约/差评危机双轴联动图。"""
    df = pd.read_csv(RESULTS_DIR / "sql_01_monthly_kpi.csv")
    x = np.arange(len(df))

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(13, 7.6), sharex=True, gridspec_kw={"height_ratios": [1.15, 1.0]}
    )
    fig.patch.set_facecolor("white")

    # 上图：月度 GMV + 活跃买家
    bars = ax1.bar(x, df["gmv"] / 1e4, color=PALETTE["navy"], alpha=0.88, width=0.62, label="月度妥投 GMV (万 BRL)")
    # 高亮 2017-11 黑五峰值
    bf_idx = df.index[df["order_month"] == "2017-11"][0]
    bars[bf_idx].set_color(PALETTE["blue"])
    ax1.annotate(
        f"2017-11 黑五峰值\n{df.loc[bf_idx, 'gmv']/1e4:.1f}万 BRL (MoM +53.6%)",
        xy=(bf_idx, df.loc[bf_idx, "gmv"] / 1e4),
        xytext=(bf_idx - 3.6, df.loc[bf_idx, "gmv"] / 1e4 + 13),
        fontsize=9.5,
        fontweight="bold",
        color=PALETTE["blue"],
        arrowprops=dict(arrowstyle="->", color=PALETTE["blue"], lw=1.3),
        bbox=dict(boxstyle="round,pad=0.35", fc="#EFF6FF", ec=PALETTE["blue"], lw=0.8),
    )

    ax1_r = ax1.twinx()
    ax1_r.plot(
        x, df["delivered_orders"], color=PALETTE["teal"], marker="o", lw=2.2, ms=5, label="已妥投订单量"
    )
    ax1.set_ylabel("月度 GMV（万 BRL）", fontsize=10.5, fontweight="bold", color=PALETTE["navy"])
    ax1_r.set_ylabel("月度订单量（笔）", fontsize=10.5, fontweight="bold", color=PALETTE["teal"])
    ax1.set_ylim(0, 142)
    ax1_r.set_ylim(0, 9200)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.spines["top"].set_visible(False)
    ax1_r.spines["top"].set_visible(False)
    ax1.set_title(
        "图1  平台月度经营大盘走势与 2018-03 履约/差评危机联动监控（2017-01 ~ 2018-08）",
        fontsize=13.5,
        fontweight="bold",
        pad=14,
        color="#0F172A",
    )
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax1_r.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", frameon=True, facecolor="white", fontsize=9.5)

    # 下图：延迟率 vs 差评率高度同步联动
    ax2.plot(
        x, df["delay_rate_pct"], color=PALETTE["orange"], marker="s", lw=2.4, ms=5.5, label="物流超时延迟率 (%)"
    )
    ax2.plot(
        x, df["bad_review_rate_pct"], color=PALETTE["red"], marker="o", lw=2.4, ms=5.5, label="1-2星差评率 (%)"
    )
    ax2.fill_between(x, df["delay_rate_pct"], alpha=0.10, color=PALETTE["orange"])

    crisis_idx = df.index[df["order_month"] == "2018-03"][0]
    ax2.axvspan(crisis_idx - 1.3, crisis_idx + 0.5, color="#FEE2E2", alpha=0.55, zorder=0)
    ax2.annotate(
        f"2018-03 履约爆仓危机\n延迟率 {df.loc[crisis_idx, 'delay_rate_pct']}% → 差评率 {df.loc[crisis_idx, 'bad_review_rate_pct']}%",
        xy=(crisis_idx, df.loc[crisis_idx, "delay_rate_pct"]),
        xytext=(crisis_idx - 6.2, 23.0),
        fontsize=9.5,
        fontweight="bold",
        color=PALETTE["red"],
        arrowprops=dict(arrowstyle="->", color=PALETTE["red"], lw=1.4),
        bbox=dict(boxstyle="round,pad=0.35", fc="#FEF2F2", ec=PALETTE["red"], lw=0.8),
    )

    corr = df["delay_rate_pct"].corr(df["bad_review_rate_pct"])
    ax2.text(
        0.015,
        0.84,
        f"月度延迟率与差评率 Pearson 相关系数 r = {corr:.3f}",
        transform=ax2.transAxes,
        fontsize=9.5,
        fontweight="bold",
        color="#334155",
        bbox=dict(boxstyle="round,pad=0.3", fc="#F8FAFC", ec="#CBD5E1"),
    )

    ax2.set_ylabel("比率（%）", fontsize=10.5, fontweight="bold", color="#334155")
    ax2.set_ylim(0, 27.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels(df["order_month"], rotation=35, ha="right", fontsize=9.5)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", fontsize=9.5)

    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "fig1_monthly_gmv_and_crisis.png", dpi=300, bbox_inches="tight")
    plt.close()


def plot_fig2_rfm_and_category_risk() -> None:
    """图 2：RFM 人群占比 vs GMV 贡献对比 + 核心品类 GMV×差评率风险四象限气泡图。"""
    rfm = pd.read_csv(RESULTS_DIR / "sql_03_rfm_segments.csv")
    cat = pd.read_csv(RESULTS_DIR / "sql_04_category_pareto.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 6.2), gridspec_kw={"width_ratios": [1.0, 1.25]})
    fig.patch.set_facecolor("white")

    # 左图：RFM 用户占比 vs GMV 占比水平对比条形图
    rfm_plot = rfm.iloc[::-1].reset_index(drop=True)
    y = np.arange(len(rfm_plot))
    labels = [s.split("_", 1)[1] for s in rfm_plot["rfm_segment"]]
    h = 0.36

    ax1.barh(y + h / 2, rfm_plot["user_share_pct"], height=h, color="#94A3B8", label="用户数占比 (%)")
    ax1.barh(y - h / 2, rfm_plot["gmv_share_pct"], height=h, color=PALETTE["navy"], label="GMV 贡献占比 (%)")
    for idx, r in rfm_plot.iterrows():
        ax1.text(r["user_share_pct"] + 0.6, idx + h / 2, f"{r['user_share_pct']:.1f}%", va="center", fontsize=8.5, color="#475569")
        ax1.text(
            r["gmv_share_pct"] + 0.6,
            idx - h / 2,
            f"{r['gmv_share_pct']:.1f}% (差评{r['bad_review_user_pct']:.1f}%)",
            va="center",
            fontsize=8.3,
            fontweight="bold",
            color=PALETTE["navy"],
        )

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=9.5, fontweight="bold")
    ax1.set_xlim(0, 62)
    ax1.set_xlabel("占比（%）", fontsize=10, fontweight="bold")
    ax1.set_title("A. 业务校准 RFM：23% 高客单首购人群贡献 54.7% GMV", fontsize=11.5, fontweight="bold", pad=10)
    ax1.grid(axis="x", linestyle="--", alpha=0.4)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", fontsize=9)

    # 右图：Top 18 核心 80% GMV 品类风险四象限气泡图
    top18 = cat.head(18).copy()
    avg_bad = 12.78
    med_gmv = top18["gmv"].median() / 1e4

    colors = [
        PALETTE["red"] if r["bad_review_rate_pct"] > avg_bad else PALETTE["teal"]
        for _, r in top18.iterrows()
    ]
    sizes = np.sqrt(top18["delivered_orders"]) * 6.5

    ax2.scatter(
        top18["gmv"] / 1e4,
        top18["bad_review_rate_pct"],
        s=sizes,
        c=colors,
        alpha=0.75,
        edgecolors="white",
        linewidths=1.2,
    )
    ax2.axhline(avg_bad, color=PALETTE["red"], linestyle="--", lw=1.2, alpha=0.75)
    ax2.axvline(med_gmv, color="#64748B", linestyle=":", lw=1.1, alpha=0.7)
    ax2.text(142, avg_bad + 0.25, f"大盘差评率均值 {avg_bad}%", ha="right", fontsize=8.8, color=PALETTE["red"], fontweight="bold")

    # 精心排布核心高危与标杆品类标签防重叠
    label_offsets = {
        "办公家具": (4, -0.3),
        "床品卫浴": (-8, 2.8),
        "家居装饰": (-14, 1.8),
        "电脑配件": (-18, 2.8),
        "钟表礼品": (2, 1.5),
        "美妆个护": (-22, -1.6),
        "运动休闲": (-18, -1.8),
        "手机通讯": (-15, 1.8),
        "母婴用品": (6, 1.3),
        "家居日用": (-14, -1.8),
        "汽车用品": (6, -0.2),
    }
    for _, r in top18.iterrows():
        cname = r["category_cn"]
        if cname in label_offsets:
            dx, dy = label_offsets[cname]
            ax2.annotate(
                f"{cname}({r['bad_review_rate_pct']:.1f}%)",
                xy=(r["gmv"] / 1e4, r["bad_review_rate_pct"]),
                xytext=(r["gmv"] / 1e4 + dx, r["bad_review_rate_pct"] + dy),
                fontsize=8.5,
                fontweight="bold" if r["bad_review_rate_pct"] > avg_bad else "normal",
                color="#991B1B" if r["bad_review_rate_pct"] > avg_bad else "#115E59",
                arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.7),
            )

    ax2.set_xlim(20, 152)
    ax2.set_ylim(8.5, 23.8)
    ax2.set_xlabel("品类妥投 GMV（万 BRL，气泡大小=订单量）", fontsize=10, fontweight="bold")
    ax2.set_ylabel("1-2星差评率（%）", fontsize=10, fontweight="bold")
    ax2.set_title("B. 前18大核心品类(80% GMV) 差评风险四象限定位", fontsize=11.5, fontweight="bold", pad=10)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle("图2  用户价值分层（RFM）与核心品类差评风险矩阵", fontsize=13.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "fig2_rfm_and_category_risk.png", dpi=300, bbox_inches="tight")
    plt.close()


def plot_fig3_logit_forest_and_delay_curve() -> None:
    """图 3：多因素 Logistic 回归 Odds Ratio 森林图 × 延迟天数逐日断崖拐点曲线（95% Wilson CI）。"""
    logit = pd.read_csv(RESULTS_DIR / "stat_02_logit_or.csv")
    curve = pd.read_csv(RESULTS_DIR / "stat_03_daily_delay_curve.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 6.0), gridspec_kw={"width_ratios": [1.05, 1.15]})
    fig.patch.set_facecolor("white")

    # 左图：Odds Ratio 森林图（剔除截距项，按 OR 排序）
    ldf = logit[logit["variable"] != "const"].sort_values("odds_ratio", ascending=True).reset_index(drop=True)
    y = np.arange(len(ldf))

    for idx, r in ldf.iterrows():
        color = PALETTE["red"] if r["odds_ratio"] >= 1.5 else (PALETTE["blue"] if r["p_value"] < 0.05 else "#94A3B8")
        ax1.plot([r["or_ci_low"], r["or_ci_high"]], [idx, idx], color=color, lw=2.2)
        ax1.scatter(r["odds_ratio"], idx, color=color, s=55, zorder=3)
        ax1.text(
            r["or_ci_high"] + 0.12,
            idx,
            f"OR={r['odds_ratio']:.2f} {r['significance']}",
            va="center",
            fontsize=8.8,
            fontweight="bold" if r["odds_ratio"] >= 1.5 else "normal",
            color=color,
        )

    ax1.axvline(1.0, color="#334155", linestyle="--", lw=1.1)
    ax1.set_yticks(y)
    ax1.set_yticklabels(ldf["variable_cn"], fontsize=9.3)
    ax1.set_xlim(0.5, 6.2)
    ax1.set_xlabel("优势比 Odds Ratio（含 95% 置信区间，虚线 OR=1 为无效应）", fontsize=9.8, fontweight="bold")
    ax1.set_title("A. 多因素 Logistic 回归差评风险归因（ROC-AUC=0.753, VIF<2.8）", fontsize=11, fontweight="bold", pad=10)
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # 右图：履约延迟逐日差评率曲线（Day -5 ~ Day +12，剔除 Day 0 样本量仅 16 的极小值或保留并平滑）
    cdf = curve[(curve["delay_day"] >= -5) & (curve["delay_day"] <= 12) & (curve["order_count"] >= 50)].copy()
    ax2.fill_between(
        cdf["delay_day"], cdf["ci_low_pct"], cdf["ci_high_pct"], color=PALETTE["red"], alpha=0.16, label="95% Wilson 置信区间"
    )
    ax2.plot(
        cdf["delay_day"], cdf["bad_review_rate_pct"], color=PALETTE["red"], marker="o", lw=2.5, ms=5.5, label="逐日 1-2星差评率 (%)"
    )

    # 高亮 48h 黄金预警窗口 (Day +1 ~ Day +2)
    ax2.axvspan(0.5, 2.5, color="#FEF3C7", alpha=0.75, zorder=0, label="黄金 48h 预警干预窗口 (Day+1~+2)")
    ax2.axvline(0.5, color="#475569", linestyle="--", lw=1.1)
    ax2.text(
        -4.9,
        25.0,
        "提前/准时送达\n差评率稳在 ~11%",
        fontsize=9.2,
        color=PALETTE["teal"],
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", fc="#F0FDFA", ec=PALETTE["teal"], lw=0.7),
    )
    ax2.annotate(
        "Day+1: 12.5%\n尚未爆发",
        xy=(1, 12.45),
        xytext=(1.6, 4.5),
        fontsize=8.8,
        fontweight="bold",
        color=PALETTE["amber"],
        arrowprops=dict(arrowstyle="->", color=PALETTE["amber"], lw=1.2),
    )
    ax2.annotate(
        "Day+3~+4 断崖崩塌！\n34.4% → 50.3%",
        xy=(4, 50.30),
        xytext=(5.3, 35.0),
        fontsize=9.3,
        fontweight="bold",
        color=PALETTE["red"],
        arrowprops=dict(arrowstyle="->", color=PALETTE["red"], lw=1.4),
        bbox=dict(boxstyle="round,pad=0.3", fc="#FEF2F2", ec=PALETTE["red"], lw=0.8),
    )
    ax2.annotate(
        "Day+7 达 76.5%",
        xy=(7, 76.54),
        xytext=(7.6, 84.0),
        fontsize=9,
        fontweight="bold",
        color="#991B1B",
        arrowprops=dict(arrowstyle="->", color="#991B1B", lw=1.2),
    )

    ax2.set_xlim(-5.5, 12.5)
    ax2.set_ylim(0, 92)
    ax2.set_xlabel("实际签收相对预计送达日的天数（负=提前，正=超时延迟）", fontsize=9.8, fontweight="bold")
    ax2.set_ylabel("1-2星差评率（%）", fontsize=10, fontweight="bold")
    ax2.set_title("B. 物流延迟逐日边际拐点：锁定超时 48 小时黄金拦截期", fontsize=11, fontweight="bold", pad=10)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", fontsize=8.8)

    fig.suptitle("图3  统计学深度归因：三大核心风险因子与履约延迟断崖拐点", fontsize=13.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "fig3_logit_forest_and_delay_curve.png", dpi=300, bbox_inches="tight")
    plt.close()


def plot_fig4_llm_root_cause_breakthrough() -> None:
    """图 4：硅基流动大模型盲审三大业务层根因堆叠对比 × 7B vs 32B 跨模型混淆矩阵。"""
    st_df = pd.read_csv(RESULTS_DIR / "llm_01_root_cause_by_stratum.csv")
    cm_df = pd.read_csv(RESULTS_DIR / "llm_03_cross_model_confusion.csv", index_col=0)
    kappa_df = pd.read_csv(RESULTS_DIR / "llm_03_cross_model_kappa.csv")
    kappa_val = float(kappa_df.loc[0, "cohen_kappa"])
    agree_val = float(kappa_df.loc[0, "raw_agreement_pct"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.8, 6.2), gridspec_kw={"width_ratios": [1.22, 1.0]})
    fig.patch.set_facecolor("white")

    # 左图：100% 堆叠柱状图（3 个业务层）
    strata = [
        ("ontime_single", "准时单件差评\n(n=150)"),
        ("ontime_multi", "准时多件/拆单差评\n(n=150)"),
        ("delayed_any", "物流超时差评\n(n=150)"),
    ]
    x = np.arange(len(strata))
    bottom = np.zeros(len(strata))

    for cause_code, cause_cn, color in CAUSE_ORDER:
        vals = []
        for st_code, _ in strata:
            v = float(
                st_df[(st_df["stratum"] == st_code) & (st_df["primary_root_cause"] == cause_code)]["share_pct"].iloc[0]
            )
            vals.append(v)
        vals = np.array(vals)
        ax1.bar(x, vals, bottom=bottom, width=0.52, color=color, edgecolor="white", linewidth=1.0, label=cause_cn)
        for i, v in enumerate(vals):
            if v >= 7.0:
                ax1.text(
                    x[i],
                    bottom[i] + v / 2,
                    f"{v:.1f}%",
                    ha="center",
                    va="center",
                    color="white",
                    fontsize=9.5,
                    fontweight="bold",
                )
        bottom += vals

    ax1.annotate(
        "证实拆单漏发假设！68.0% vs 7.3% (9.3倍, p=7.9e-27)",
        xy=(1.0, 80.5),
        xytext=(1.0, 107.5),
        ha="center",
        fontsize=9.0,
        fontweight="bold",
        color="#9A3412",
        arrowprops=dict(arrowstyle="->", color="#EA580C", lw=1.4),
        bbox=dict(boxstyle="round,pad=0.32", fc="#FFF7ED", ec="#EA580C", lw=0.85),
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels([s[1] for s in strata], fontsize=10, fontweight="bold")
    ax1.set_ylim(0, 119)
    ax1.set_ylabel("主根因占比（%）", fontsize=10, fontweight="bold")
    ax1.set_title("A. LLM 严格盲审根因分布（χ²=355.0, Cramér's V=0.628）", fontsize=11, fontweight="bold", pad=10)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, frameon=False, fontsize=8.8)

    # 右图：7B vs 32B 跨模型一致性混淆矩阵热力图
    short_labels = ["物流/丢件", "少发/拆单", "质量破损", "发错/不符", "客服售后", "情绪未明"]
    mat = cm_df.values
    im = ax2.imshow(mat, cmap="Blues", aspect="auto")
    ax2.set_xticks(np.arange(len(short_labels)))
    ax2.set_yticks(np.arange(len(short_labels)))
    ax2.set_xticklabels(short_labels, rotation=28, ha="right", fontsize=9)
    ax2.set_yticklabels(short_labels, fontsize=9)
    ax2.set_xlabel("Qwen2.5-7B 批量挖掘标签", fontsize=10, fontweight="bold")
    ax2.set_ylabel("Qwen2.5-32B 强模型审计标签", fontsize=10, fontweight="bold")
    ax2.set_title(
        f"B. 跨模型质量审计（N=60 | 一致率 {agree_val:.1f}% | κ={kappa_val:.4f}）",
        fontsize=11,
        fontweight="bold",
        pad=10,
    )

    thresh = mat.max() * 0.5
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            ax2.text(
                j,
                i,
                str(val) if val > 0 else "·",
                ha="center",
                va="center",
                color="white" if val > thresh else ("#0F172A" if val > 0 else "#CBD5E1"),
                fontsize=10.5 if val > 0 else 9,
                fontweight="bold" if i == j and val > 0 else "normal",
            )

    fig.suptitle("图4  硅基流动大模型跨语言差评挖掘：拆单漏发与虚假签收黑盒破案", fontsize=13.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "fig4_llm_root_cause_breakthrough.png", dpi=300, bbox_inches="tight")
    plt.close()


def plot_fig5_repurchase_and_business_impact(sizing_df: pd.DataFrame, summary: dict) -> None:
    """图 5：首单体验对复购率的差异化杀伤（-20.6%）× 三大治理抓手 MECE 差评压降瀑布图。"""
    rep = pd.read_csv(RESULTS_DIR / "stat_04_first_order_repurchase.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.8), gridspec_kw={"width_ratios": [1.0, 1.18]})
    fig.patch.set_facecolor("white")

    # 左图：首单体验 -> 后续复购率分组柱状图
    x = np.arange(len(rep))
    w = 0.34
    ax1.bar(x - w / 2, rep["ctrl_rate_pct"], width=w, color=PALETTE["teal"], label="对照组（好评 / 准时送达）")
    ax1.bar(x + w / 2, rep["treat_rate_pct"], width=w, color=PALETTE["red"], label="实验组（差评 / 物流延迟）")

    xlabels = ["首单差评\nvs 首单好评", "首单物流延迟\nvs 首单准时", "首单准时差评\nvs 准时好评"]
    for idx, r in rep.iterrows():
        ax1.text(idx - w / 2, r["ctrl_rate_pct"] + 0.08, f"{r['ctrl_rate_pct']:.2f}%", ha="center", fontsize=8.8, fontweight="bold", color="#115E59")
        ax1.text(idx + w / 2, r["treat_rate_pct"] + 0.08, f"{r['treat_rate_pct']:.2f}%", ha="center", fontsize=8.8, fontweight="bold", color="#991B1B")
        sig_txt = f"-{r['repurchase_drop_pct']:.1f}%\n(p={r['p_value']:.4f})" if r["p_value"] < 0.05 else f"-{r['repurchase_drop_pct']:.1f}%\n(ns, p=0.87)"
        badge_fc = "#FEF2F2" if r["p_value"] < 0.05 else "#F1F5F9"
        badge_ec = PALETTE["red"] if r["p_value"] < 0.05 else "#94A3B8"
        ax1.text(
            idx,
            max(r["ctrl_rate_pct"], r["treat_rate_pct"]) + 0.45,
            sig_txt,
            ha="center",
            fontsize=8.6,
            fontweight="bold",
            color="#991B1B" if r["p_value"] < 0.05 else "#475569",
            bbox=dict(boxstyle="round,pad=0.25", fc=badge_fc, ec=badge_ec, lw=0.8),
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels(xlabels, fontsize=9.8, fontweight="bold")
    ax1.set_ylim(0, 4.95)
    ax1.set_ylabel("后续复购率（%，控制 >=90 天观察窗）", fontsize=9.8, fontweight="bold")
    ax1.set_title("A. 首单履约延迟重创平台信任（复购暴跌 20.6%）", fontsize=11, fontweight="bold", pad=10)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", fontsize=8.8)

    # 右图：三大 MECE 治理抓手预期差评压降瀑布图
    levers = sizing_df.iloc[:3]
    base_bad = summary["total_bad"]
    l1, l2, l3 = [int(v) for v in levers["est_saved_bad_orders"].tolist()]
    final_bad = base_bad - (l1 + l2 + l3)

    wf_labels = ["当前大盘\n差评总数", "① 48h超时预警\n与干线分流", "② 多件拆单提醒\n与出库复核", "③ 53家红牌卖家\n品控与防假签", "治理后预期\n差评总数"]
    heights = [base_bad, l1, l2, l3, final_bad]
    bottoms = [0, base_bad - l1, base_bad - l1 - l2, base_bad - l1 - l2 - l3, 0]
    wf_colors = [PALETTE["slate"], PALETTE["teal"], PALETTE["blue"], PALETTE["sky"], PALETTE["navy"]]

    x2 = np.arange(len(wf_labels))
    ax2.bar(x2, heights, bottom=bottoms, width=0.55, color=wf_colors, edgecolor="white", linewidth=1.2)

    # 数值标注
    ax2.text(0, base_bad + 220, f"{base_bad:,}\n({summary['baseline_bad_rate_pct']:.2f}%)", ha="center", fontsize=9, fontweight="bold", color="#334155")
    ax2.text(1, base_bad - l1 / 2, f"-{l1:,}", ha="center", va="center", fontsize=9.5, fontweight="bold", color="white")
    ax2.text(2, base_bad - l1 - l2 / 2, f"-{l2:,}", ha="center", va="center", fontsize=9.5, fontweight="bold", color="white")
    ax2.text(3, base_bad - l1 - l2 + 180, f"-{l3:,}", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=PALETTE["sky"])
    ax2.text(4, final_bad + 220, f"{final_bad:,}\n({summary['new_bad_rate_pct']:.2f}%)", ha="center", fontsize=9, fontweight="bold", color=PALETTE["navy"])

    ax2.text(
        0.52,
        0.86,
        f"三大抓手保守合计压降差评 {summary['total_saved_bad']:,} 笔 (-{summary['relative_bad_drop_pct']}%)\n"
        f"大盘差评率 {summary['baseline_bad_rate_pct']:.2f}% → {summary['new_bad_rate_pct']:.2f}%\n"
        f"预计保护高危/复购 GMV 约 {summary['saved_at_risk_gmv']/1e4:.1f} 万 BRL",
        transform=ax2.transAxes,
        ha="center",
        fontsize=8.8,
        fontweight="bold",
        color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.35", fc="#F0FDFA", ec=PALETTE["teal"], lw=0.9),
    )

    ax2.set_xticks(x2)
    ax2.set_xticklabels(wf_labels, fontsize=9, fontweight="bold")
    ax2.set_ylim(0, base_bad * 1.24)
    ax2.set_ylabel("已妥投差评订单量（笔）", fontsize=9.8, fontweight="bold")
    ax2.set_title("B. 三大 MECE 运营抓手保守收益测算（差评压降瀑布图）", fontsize=11, fontweight="bold", pad=10)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle("图5  复购影响检验与业务落地量化收益测算（Business Impact Sizing）", fontsize=13.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "fig5_repurchase_and_business_impact.png", dpi=300, bbox_inches="tight")
    plt.close()


def main() -> None:
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    weighted_df, sizing_df, summary = compute_business_impact()

    print("================ Step 5: 大盘加权根因反推 & MECE 商业收益测算 ================\n")
    print("[1] 事后分层加权反推：全平台已妥投差评真实根因结构 (N={:,})：".format(summary["total_bad"]))
    print(
        weighted_df[["cause_cn", "est_platform_bad_orders", "est_platform_share_pct"]].to_string(index=False)
    )

    print("\n[2] 三大治理抓手 MECE 收益测算（保守情景）：")
    print(
        sizing_df[["lever", "addressable_bad_orders", "est_saved_bad_orders", "bad_rate_drop_pp"]].to_string(index=False)
    )
    print(
        f"\n  -> 总结：全平台差评预计从 {summary['total_bad']:,} 笔降至 {summary['total_bad']-summary['total_saved_bad']:,} 笔"
        f"（相对下降 {summary['relative_bad_drop_pct']}%，大盘差评率 {summary['baseline_bad_rate_pct']}% -> {summary['new_bad_rate_pct']}%），"
        f"预计保护高危/复购 GMV 约 {summary['saved_at_risk_gmv']:,.2f} BRL。"
    )

    print("\n[3] 生成 5 张 300 DPI 中文作品集图表...")
    plot_fig1_monthly_gmv_and_crisis()
    plot_fig2_rfm_and_category_risk()
    plot_fig3_logit_forest_and_delay_curve()
    plot_fig4_llm_root_cause_breakthrough()
    plot_fig5_repurchase_and_business_impact(sizing_df, summary)
    for p in sorted(CHARTS_DIR.glob("fig*.png")):
        print(f"  [完成] {p.name} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
