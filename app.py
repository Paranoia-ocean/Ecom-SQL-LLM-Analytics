"""
Ecom-SQL-LLM-Analytics 交互式电商经营与大模型差评挖掘看板 (Streamlit + Plotly)
========================================================================
启动方式：
    streamlit run app.py
或双击项目根目录下的 run_dashboard.bat
"""

import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI
from plotly.subplots import make_subplots

PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_ROOT / "results"

st.set_page_config(
    page_title="电商用户行为与大模型差评挖掘看板 | Olist SQL+Python+LLM",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# 自定义现代浅色商务主题样式
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.4rem; padding-bottom: 2rem; }
    div[data-testid="stMetric"] {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 14px 16px;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }
    .insight-box {
        background-color: #F0F9FF;
        border-left: 4px solid #0284C7;
        padding: 12px 16px;
        border-radius: 6px;
        margin-bottom: 1rem;
        font-size: 0.94rem;
        color: #0F172A;
    }
    .warn-box {
        background-color: #FEF2F2;
        border-left: 4px solid #DC2626;
        padding: 12px 16px;
        border-radius: 6px;
        margin-bottom: 1rem;
        font-size: 0.94rem;
        color: #7F1D1D;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

CAUSE_COLORS = {
    "物流超时/未收到/丢件": "#DC2626",
    "少发漏发/拆单未齐/缺配件": "#EA580C",
    "少发漏发/拆单未齐": "#EA580C",
    "质量瑕疵/破损/故障/假货": "#D97706",
    "质量瑕疵/破损/假货": "#D97706",
    "发错货/图文不符/尺码颜色错": "#7C3AED",
    "发错货/图文不符": "#7C3AED",
    "客服失联/售后退换退款难": "#2563EB",
    "客服失联/售后退款难": "#2563EB",
    "情绪宣泄/未说明具体原因": "#94A3B8",
    "情绪宣泄/未明原因": "#94A3B8",
}

LIVE_SYSTEM_PROMPT = """你是资深跨境电商 VOC 差评分析专家，精通葡语、英语、中文。
请将输入的用户差评严格分类到以下 6 个互斥英文枚举之一：
- DELIVERY_DELAY_OR_LOST (物流超时/未收到/丢件)
- MISSING_OR_PARTIAL_ITEM (少发漏发/拆单未齐/缺配件)
- PRODUCT_QUALITY_DEFECT (质量瑕疵/破损/故障/假货)
- WRONG_ITEM_OR_MISMATCH (发错货/图文不符/尺码颜色错)
- CUSTOMER_SERVICE_REFUND (客服失联/售后退换退款难)
- OTHER_OR_UNCLEAR (情绪宣泄/未说明具体原因)

仅输出合法 JSON：
{"primary_root_cause": "枚举之一", "urgency_score": 1到5整数, "zh_translation": "中文译文(如本身是中文则原样概括)", "zh_summary": "15字内工单摘要", "suggested_action": "一句话客服/运营处理建议"}"""

CAUSE_EN_TO_CN = {
    "DELIVERY_DELAY_OR_LOST": "物流超时/未收到/丢件",
    "MISSING_OR_PARTIAL_ITEM": "少发漏发/拆单未齐/缺配件",
    "PRODUCT_QUALITY_DEFECT": "质量瑕疵/破损/故障/假货",
    "WRONG_ITEM_OR_MISMATCH": "发错货/图文不符/尺码颜色错",
    "CUSTOMER_SERVICE_REFUND": "客服失联/售后退换退款难",
    "OTHER_OR_UNCLEAR": "情绪宣泄/未说明具体原因",
}


@st.cache_data
def load_all_results() -> dict[str, pd.DataFrame]:
    files = {
        "monthly": "sql_01_monthly_kpi.csv",
        "cohort": "sql_02_cohort_retention.csv",
        "rfm": "sql_03_rfm_segments.csv",
        "category": "sql_04_category_pareto.csv",
        "sla": "sql_05_delivery_sla.csv",
        "sellers": "sql_06_high_risk_sellers.csv",
        "mw": "stat_01_mannwhitney_effects.csv",
        "logit": "stat_02_logit_or.csv",
        "logit_sum": "stat_02_logit_summary.csv",
        "daily_curve": "stat_03_daily_delay_curve.csv",
        "repurchase": "stat_04_first_order_repurchase.csv",
        "llm_full": "llm_mined_reviews_full.csv",
        "llm_stratum": "llm_01_root_cause_by_stratum.csv",
        "llm_cat": "llm_02_root_cause_by_category.csv",
        "llm_kappa": "llm_03_cross_model_kappa.csv",
        "llm_cm": "llm_03_cross_model_confusion.csv",
        "weighted": "impact_01_weighted_root_causes.csv",
        "sizing": "impact_02_business_sizing.csv",
    }
    data = {}
    for k, fname in files.items():
        p = RESULTS_DIR / fname
        if not p.exists():
            raise FileNotFoundError(f"缺少分析产出文件：{p}，请先依次运行 step1~step5 脚本。")
        if k == "llm_cm":
            data[k] = pd.read_csv(p, index_col=0)
        else:
            data[k] = pd.read_csv(p)
    return data


def classify_live_review(text: str, category: str) -> dict:
    load_dotenv(PROJECT_ROOT / ".env")
    api_key = os.getenv("SILICONFLOW_API_KEY", "").strip()
    base_url = os.getenv("SILICONFLOW_BASE_URL", "https://api.siliconflow.cn/v1").strip()
    if not api_key or api_key.startswith("sk-请替换"):
        raise ValueError("未在 .env 中检测到有效的 SILICONFLOW_API_KEY")

    client = OpenAI(api_key=api_key, base_url=base_url)
    resp = client.chat.completions.create(
        model="Qwen/Qwen2.5-7B-Instruct",
        temperature=0.0,
        max_tokens=280,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": LIVE_SYSTEM_PROMPT},
            {"role": "user", "content": f"商品品类：{category}\n差评原文：{text}"},
        ],
        timeout=30,
    )
    raw = (resp.choices[0].message.content or "").strip()
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw)
    return json.loads(raw)


def main() -> None:
    data = load_all_results()

    # ========================================================================
    # 侧边栏导航与项目概览
    # ========================================================================
    with st.sidebar:
        st.title("🛒 电商数分 × LLM 驾驶舱")
        st.caption("Olist 9表真实跨境电商数据（99,441 订单）\nSQL 数仓 + 统计归因 + 硅基流动大模型")
        st.divider()
        page = st.radio(
            "选择分析模块",
            [
                "1. 经营大盘与品类/卖家风控",
                "2. RFM 价值分层与复购诊断",
                "3. 统计归因与收益沙盘模拟器",
                "4. LLM 跨语言差评挖掘与实时演示",
            ],
        )
        st.divider()
        st.markdown("**项目技术栈**")
        st.markdown(
            "- **数仓与 SQL**：SQLite 9 表 + DWD 宽表 + 6 组窗口函数脚本\n"
            "- **统计建模**：Mann-Whitney U / Logistic OR / Wilson CI / 右删失复购检验\n"
            "- **大模型 VOC**：`Qwen2.5-7B` 盲审挖掘 + `32B` 跨模型审计 (κ=0.8477)"
        )

    # ========================================================================
    # 页面 1：经营大盘与品类/卖家风控
    # ========================================================================
    if page.startswith("1."):
        st.header("📈 1. 经营大盘监控、品类风险四象限与红牌卖家预警")
        st.markdown(
            '<div class="insight-box"><b>核心发现：</b>'
            '2017-11 黑五创下 GMV 峰值（115.3万 BRL，MoM +53.6%）；2018-03 爆发履约危机，延迟率飙升至 '
            '<b>21.36%</b> 带动差评率同步跳涨至 <b>21.19%</b>（月度相关性 r = 0.884）。前 18 个品类贡献 80%+ GMV，'
            '<b>办公家具(21.9%)、床品卫浴(15.8%)、家居装饰(14.8%)、电脑配件(14.5%)</b> 为高 GMV 高差评头号治理区。</div>',
            unsafe_allow_html=True,
        )

        monthly = data["monthly"]
        sellers = data["sellers"]
        red_cnt = int(sellers["alert_level"].str.startswith("红牌").sum())
        yellow_cnt = int(sellers["alert_level"].str.startswith("黄牌").sum())

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("完整窗口妥投 GMV", f"{monthly['gmv'].sum()/1e4:,.1f} 万 BRL", "2017-01 ~ 2018-08")
        c2.metric("完整窗口妥投订单", f"{int(monthly['delivered_orders'].sum()):,} 笔", f"均单价 {monthly['aov'].mean():.1f} BRL")
        c3.metric("2018-03 危机月差评率", "21.19%", "+8.4 pp vs 大盘常态", delta_color="inverse")
        c4.metric("腰头部风险卖家预警", f"{red_cnt} 红 / {yellow_cnt} 黄", "门槛 >=50 单 (共425家)", delta_color="off")

        # 交互时间滑块
        months = monthly["order_month"].tolist()
        start_m, end_m = st.select_slider("筛选月度观察区间", options=months, value=(months[0], months[-1]))
        m_sub = monthly[(monthly["order_month"] >= start_m) & (monthly["order_month"] <= end_m)]

        fig_m = make_subplots(
            rows=2,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.08,
            subplot_titles=("月度妥投 GMV（万 BRL）与订单量走势", "物流超时延迟率 vs 1-2星差评率联动监控"),
            specs=[[{"secondary_y": True}], [{"secondary_y": False}]],
        )
        fig_m.add_trace(
            go.Bar(x=m_sub["order_month"], y=m_sub["gmv"] / 1e4, name="妥投 GMV (万BRL)", marker_color="#1E3A5F"),
            row=1, col=1, secondary_y=False,
        )
        fig_m.add_trace(
            go.Scatter(x=m_sub["order_month"], y=m_sub["delivered_orders"], name="订单量", mode="lines+markers", line=dict(color="#0D9488", width=2.5)),
            row=1, col=1, secondary_y=True,
        )
        fig_m.add_trace(
            go.Scatter(x=m_sub["order_month"], y=m_sub["delay_rate_pct"], name="延迟率 (%)", mode="lines+markers", line=dict(color="#EA580C", width=2.5)),
            row=2, col=1,
        )
        fig_m.add_trace(
            go.Scatter(x=m_sub["order_month"], y=m_sub["bad_review_rate_pct"], name="差评率 (%)", mode="lines+markers", line=dict(color="#DC2626", width=2.5)),
            row=2, col=1,
        )
        fig_m.update_layout(height=540, hovermode="x unified", legend=dict(orientation="h", y=1.08))
        st.plotly_chart(fig_m, width="stretch")

        st.subheader("品类风险四象限 × 高风险卖家预警清单")
        col_l, col_r = st.columns([1.25, 1.0])
        with col_l:
            cat = data["category"]
            top_n = st.slider("展示 GMV 排名前 N 个品类", 10, 40, 18)
            cat_sub = cat.head(top_n)
            fig_cat = px.scatter(
                cat_sub,
                x=cat_sub["gmv"] / 1e4,
                y="bad_review_rate_pct",
                size="delivered_orders",
                color="risk_quadrant",
                hover_name="category_cn",
                hover_data={"gmv": ":,.0f", "delivered_orders": ":,", "delay_rate_pct": True, "cum_gmv_share_pct": True},
                text="category_cn",
                color_discrete_map={
                    "核心高危品类(高GMV+高差评)": "#DC2626",
                    "核心健康品类(高GMV+低差评)": "#0D9488",
                    "长尾隐患品类(低GMV+高差评)": "#F59E0B",
                    "长尾平稳品类(低GMV+低差评)": "#94A3B8",
                },
                labels={"x": "品类 GMV（万 BRL）", "bad_review_rate_pct": "1-2星差评率 (%)"},
                title=f"Top {top_n} 品类 GMV × 差评率四象限（气泡大小=订单量）",
            )
            fig_cat.update_traces(textposition="top center", textfont_size=10)
            fig_cat.add_hline(y=12.78, line_dash="dash", line_color="#DC2626", annotation_text="大盘均值 12.78%")
            fig_cat.update_layout(height=470, legend=dict(orientation="h", y=-0.22))
            st.plotly_chart(fig_cat, width="stretch")

        with col_r:
            alert_filter = st.multiselect(
                "筛选卖家预警等级",
                options=sellers["alert_level"].unique().tolist(),
                default=["红牌高危(差评率>=20%)"],
            )
            s_sub = sellers[sellers["alert_level"].isin(alert_filter)].copy()
            st.caption(f"当前命中 **{len(s_sub)}** 家腰头部卖家（订单量 >= 50），按差评率降序排列：")
            st.dataframe(
                s_sub[
                    ["risk_rank", "seller_id", "seller_state", "delivered_orders", "seller_gmv", "delay_rate_pct", "bad_review_rate_pct", "alert_level"]
                ].rename(
                    columns={
                        "risk_rank": "风险排名",
                        "seller_id": "卖家ID",
                        "seller_state": "所在州",
                        "delivered_orders": "订单数",
                        "seller_gmv": "GMV(BRL)",
                        "delay_rate_pct": "延迟率%",
                        "bad_review_rate_pct": "差评率%",
                        "alert_level": "预警等级",
                    }
                ),
                height=410,
                width="stretch",
                hide_index=True,
            )

    # ========================================================================
    # 页面 2：RFM 价值分层与复购诊断
    # ========================================================================
    elif page.startswith("2."):
        st.header("👥 2. 业务校准 RFM 用户分层与首单体验复购诊断")
        st.markdown(
            '<div class="insight-box"><b>核心发现：</b>'
            '因 96.9% 真实用户仅下单 1 次，机械 <code>NTILE(5)</code> 对频次 F 失真；采用业务校准分层后可见，'
            '仅占 <b>23.1%</b> 的高客单首购人群贡献了 <b>54.7%</b> GMV。更重要的是，严格控制 ≥90 天观察窗检验发现：'
            '<b>首单遭遇物流延迟会导致后续复购率暴跌 20.6% (p=0.0025)</b>，而准时单差评对全站复购无显著杀伤 (p=0.87)！</div>',
            unsafe_allow_html=True,
        )

        rfm = data["rfm"].copy()
        rfm["分层名称"] = rfm["rfm_segment"].str.split("_", n=1).str[1]
        rep = data["repurchase"]

        col1, col2 = st.columns([1.2, 1.0])
        with col1:
            fig_rfm = go.Figure()
            fig_rfm.add_trace(go.Bar(y=rfm["分层名称"], x=rfm["user_share_pct"], name="用户数占比 (%)", orientation="h", marker_color="#94A3B8"))
            fig_rfm.add_trace(go.Bar(y=rfm["分层名称"], x=rfm["gmv_share_pct"], name="GMV 贡献占比 (%)", orientation="h", marker_color="#1E3A5F"))
            fig_rfm.update_layout(
                barmode="group",
                title="RFM 七大人群：用户占比 vs GMV 贡献占比",
                xaxis_title="占比 (%)",
                yaxis=dict(autorange="reversed"),
                height=420,
                legend=dict(orientation="h", y=1.08),
            )
            st.plotly_chart(fig_rfm, width="stretch")

        with col2:
            fig_rep = go.Figure()
            x_lbl = ["首单差评 vs 好评", "首单延迟 vs 准时", "首单准时差评 vs 好评"]
            fig_rep.add_trace(go.Bar(x=x_lbl, y=rep["ctrl_rate_pct"], name="对照组（好评/准时）", marker_color="#0D9488", text=rep["ctrl_rate_pct"].map(lambda v: f"{v:.2f}%"), textposition="outside"))
            fig_rep.add_trace(go.Bar(x=x_lbl, y=rep["treat_rate_pct"], name="实验组（差评/延迟）", marker_color="#DC2626", text=rep["treat_rate_pct"].map(lambda v: f"{v:.2f}%"), textposition="outside"))
            fig_rep.update_layout(
                barmode="group",
                title="首单体验对后续复购率的影响（控制 ≥90天观察窗）",
                yaxis_title="后续复购率 (%)",
                yaxis_range=[0, 4.4],
                height=420,
                legend=dict(orientation="h", y=1.08),
            )
            st.plotly_chart(fig_rep, width="stretch")

        st.subheader("RFM 分层指标明细与差异化运营动作建议")
        playbook = {
            "高价值核心复购客": "VIP 优先履约通道 + 专属客服 + 新品内测权益",
            "近期活跃复购客": "满减券/组合购提客单，向上迁徙至核心复购层",
            "沉睡复购召回客": "高权重短信/邮件召回券，排查历史差评并定向致歉",
            "近期高客单潜力新客": "【头号增长抓手】首单后 14 天精准复购券 + 严控二单履约",
            "近期普通新客": "品类关联推荐 + 低门槛二次复购激励",
            "历史高客单流失客": "大额流失召回券（优先激活无差评记录人群）",
            "历史低价值沉睡客": "低成本自动化邮件触达，不投入高额补贴",
        }
        rfm["差异化运营策略"] = rfm["分层名称"].map(playbook)
        st.dataframe(
            rfm[["分层名称", "user_count", "user_share_pct", "gmv_share_pct", "avg_monetary", "bad_review_user_pct", "差异化运营策略"]].rename(
                columns={
                    "user_count": "用户数",
                    "user_share_pct": "用户占比%",
                    "gmv_share_pct": "GMV占比%",
                    "avg_monetary": "人均消费(BRL)",
                    "bad_review_user_pct": "差评用户占比%",
                }
            ),
            width="stretch",
            hide_index=True,
        )

    # ========================================================================
    # 页面 3：统计归因与收益沙盘模拟器
    # ========================================================================
    elif page.startswith("3."):
        st.header("🧪 3. 统计学深度归因（Logistic 回归）与运营收益实时沙盘")

        logit = data["logit"]
        lsum = data["logit_sum"].iloc[0]
        curve = data["daily_curve"]

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("回归有效样本量", f"{int(lsum['n_samples']):,} 笔", "已妥投完整特征订单")
        m2.metric("样本外 ROC-AUC", f"{lsum['test_roc_auc']:.4f}", "分层 80/20 测试集")
        m3.metric("最大 VIF 共线性", f"{lsum['max_vif']:.3f}", "< 5 无多重共线性")
        m4.metric("Top3 核弹风险因子", "超时 / 拆单 / 多件", "OR = 4.59 / 3.88 / 2.92")

        col_a, col_b = st.columns([1.05, 1.15])
        with col_a:
            ldf = logit[logit["variable"] != "const"].sort_values("odds_ratio", ascending=True)
            colors = ["#DC2626" if v >= 1.5 else ("#2563EB" if p < 0.05 else "#94A3B8") for v, p in zip(ldf["odds_ratio"], ldf["p_value"])]
            fig_or = go.Figure()
            fig_or.add_trace(
                go.Scatter(
                    x=ldf["odds_ratio"],
                    y=ldf["variable_cn"],
                    mode="markers+text",
                    text=[f"OR={v:.2f} {s}" for v, s in zip(ldf["odds_ratio"], ldf["significance"])],
                    textposition="middle right",
                    marker=dict(size=10, color=colors),
                    error_x=dict(
                        type="data",
                        symmetric=False,
                        array=ldf["or_ci_high"] - ldf["odds_ratio"],
                        arrayminus=ldf["odds_ratio"] - ldf["or_ci_low"],
                        color="#64748B",
                    ),
                    name="Odds Ratio (95% CI)",
                )
            )
            fig_or.add_vline(x=1.0, line_dash="dash", line_color="#334155")
            fig_or.update_layout(
                title="多因素 Logistic 回归优势比（Odds Ratio 森林图）",
                xaxis_title="Odds Ratio（虚线 1.0 为无效应）",
                xaxis_range=[0.4, 6.2],
                height=440,
            )
            st.plotly_chart(fig_or, width="stretch")

        with col_b:
            cdf = curve[(curve["delay_day"] >= -5) & (curve["delay_day"] <= 12) & (curve["order_count"] >= 50)]
            fig_c = go.Figure()
            fig_c.add_vrect(x0=0.5, x1=2.5, fillcolor="#FEF3C7", opacity=0.6, line_width=0, annotation_text="48h 黄金预警窗", annotation_position="top left")
            fig_c.add_trace(
                go.Scatter(
                    x=pd.concat([cdf["delay_day"], cdf["delay_day"][::-1]]),
                    y=pd.concat([cdf["ci_high_pct"], cdf["ci_low_pct"][::-1]]),
                    fill="toself",
                    fillcolor="rgba(220,38,38,0.14)",
                    line=dict(color="rgba(255,255,255,0)"),
                    name="95% Wilson CI",
                )
            )
            fig_c.add_trace(
                go.Scatter(
                    x=cdf["delay_day"],
                    y=cdf["bad_review_rate_pct"],
                    mode="lines+markers",
                    line=dict(color="#DC2626", width=3),
                    name="逐日差评率 (%)",
                )
            )
            fig_c.update_layout(
                title="物流延迟逐日边际拐点（Day+3~+4 断崖暴涨至 50.3%）",
                xaxis_title="实际签收相对预计送达日天数（负=提前，正=超时）",
                yaxis_title="1-2星差评率 (%)",
                height=440,
                legend=dict(orientation="h", y=1.08),
            )
            st.plotly_chart(fig_c, width="stretch")

        # 互动收益沙盘模拟器
        st.divider()
        st.subheader("🎛️ 业务落地收益实时沙盘模拟器（MECE 去重测算）")
        st.caption("拖动下方三个策略的保守/乐观达成比例，实时推演全平台差评压降幅度与保护 GMV 空间（面试现场回答敏感性分析神器）：")

        s1, s2, s3 = st.columns(3)
        p_delay = s1.slider("① 48h 超时预警：重度延迟差评压降率 (%)", 10, 60, 30, step=5)
        p_multi = s2.slider("② 多件拆单复核：少发漏发差评压降率 (%)", 15, 80, 50, step=5)
        p_red = s3.slider("③ 53家红牌卖家整改：超额差评收敛率 (%)", 15, 80, 50, step=5)

        total_orders = 95824
        base_bad = 12270
        aov = 159.8
        saved_1 = round(3635 * p_delay / 100.0)
        saved_2 = round(1492 * p_multi / 100.0)
        saved_3 = round(416 * p_red / 100.0)
        total_saved = saved_1 + saved_2 + saved_3
        new_bad = base_bad - total_saved
        old_rate = base_bad * 100.0 / total_orders
        new_rate = new_bad * 100.0 / total_orders
        est_gmv = total_saved * aov * 0.35 + round(5018 * p_delay / 100.0 * 0.00726, 1) * aov

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("预计压降差评总数", f"-{total_saved:,} 笔", f"相对下降 -{total_saved*100/base_bad:.1f}%")
        k2.metric("治理后大盘差评率", f"{new_rate:.2f}%", f"{new_rate - old_rate:+.2f} pp (基线 {old_rate:.2f}%)", delta_color="inverse")
        k3.metric("预计保护风险/复购 GMV", f"{est_gmv/1e4:.2f} 万 BRL", f"约 {est_gmv:,.0f} BRL")
        k4.metric("第一大收益贡献抓手", "48h 超时预警" if saved_1 >= saved_2 else "多件拆单复核", f"贡献 {max(saved_1, saved_2):,} 笔")

        fig_wf = go.Figure(
            go.Waterfall(
                orientation="v",
                measure=["absolute", "relative", "relative", "relative", "total"],
                x=["当前差评基线", "① 48h超时预警", "② 拆单分包复核", "③ 红牌卖家整改", "治理后预期差评"],
                y=[base_bad, -saved_1, -saved_2, -saved_3, 0],
                text=[f"{base_bad:,}", f"-{saved_1:,}", f"-{saved_2:,}", f"-{saved_3:,}", f"{new_bad:,}"],
                textposition="outside",
                decreasing={"marker": {"color": "#0D9488"}},
                totals={"marker": {"color": "#1E3A5F"}},
            )
        )
        fig_wf.update_layout(title="三大治理抓手差评压降瀑布图（实时动态响应）", yaxis_title="差评订单数（笔）", height=390)
        st.plotly_chart(fig_wf, width="stretch")

    # ========================================================================
    # 页面 4：LLM 跨语言差评挖掘与实时演示
    # ========================================================================
    else:
        st.header("🤖 4. 硅基流动大模型跨语言 VOC 挖掘与在线实时归因演示")

        kappa_row = data["llm_kappa"].iloc[0]
        st.markdown(
            f'<div class="warn-box"><b>核心破案结论（严格盲审无信息泄漏）：</b>'
            f'① 准时多件/拆单组中高达 <b>68.0%</b> 差评源于<b>少发漏发/拆单未齐</b>（准时单件组仅 7.3%，9.3倍，p=7.9e-27）；'
            f'② 准时单件组中竟有 <b>21.3%</b> 暴露出<b>“系统标记已妥投但用户未收到”的虚假签收黑洞</b>；'
            f'③ <code>Qwen2.5-7B</code> 与 <code>32B</code> 强模型 60 条分层复评一致率 <b>{kappa_row["raw_agreement_pct"]}%</b>，'
            f'<b>Cohen\'s κ = {kappa_row["cohen_kappa"]}</b>（极高度一致）。</div>',
            unsafe_allow_html=True,
        )

        col_l, col_r = st.columns([1.2, 1.0])
        with col_l:
            st_df = data["llm_stratum"]
            fig_st = px.bar(
                st_df,
                x="stratum_cn",
                y="share_pct",
                color="cause_cn",
                text=st_df["share_pct"].map(lambda v: f"{v:.1f}%" if v >= 7 else ""),
                color_discrete_map=CAUSE_COLORS,
                category_orders={"stratum_cn": ["准时单件差评", "准时多件/拆单差评", "物流超时差评"]},
                labels={"stratum_cn": "业务分层（每层 n=150）", "share_pct": "主根因占比 (%)", "cause_cn": "差评主根因"},
                title="三大业务层 LLM 盲审根因分布（χ²=355.0, Cramér's V=0.628）",
            )
            fig_st.update_layout(height=430, legend=dict(orientation="h", y=-0.25))
            st.plotly_chart(fig_st, width="stretch")

        with col_r:
            w_df = data["weighted"]
            fig_pie = px.pie(
                w_df,
                names="cause_cn",
                values="est_platform_bad_orders",
                hole=0.45,
                color="cause_cn",
                color_discrete_map=CAUSE_COLORS,
                title="事后分层加权反推：全平台 12,270 笔差评真实根因占比",
            )
            fig_pie.update_traces(textinfo="percent+label", textposition="outside")
            fig_pie.update_layout(height=430, showlegend=False)
            st.plotly_chart(fig_pie, width="stretch")

        # 450 条工单多维检索引擎
        st.subheader("🔎 450 条结构化跨境差评工单检索引擎")
        full = data["llm_full"].copy()
        f1, f2, f3, f4 = st.columns(4)
        sel_stratum = f1.multiselect("业务分层", full["stratum_cn"].unique().tolist(), default=full["stratum_cn"].unique().tolist())
        sel_cause = f2.multiselect("LLM 主根因", full["cause_cn"].unique().tolist(), default=full["cause_cn"].unique().tolist())
        min_urg = f3.slider("最低紧急度", 1, 5, 1)
        kw = f4.text_input("中文摘要/译文关键词检索", placeholder="例如：少发 / 假货 / 未收到")

        filt = full[
            full["stratum_cn"].isin(sel_stratum)
            & full["cause_cn"].isin(sel_cause)
            & (full["urgency_score"] >= min_urg)
        ]
        if kw.strip():
            filt = filt[
                filt["zh_summary"].astype(str).str.contains(kw, case=False, na=False)
                | filt["zh_translation"].astype(str).str.contains(kw, case=False, na=False)
            ]
        st.caption(f"命中 **{len(filt)} / {len(full)}** 条真实跨境电商差评工单：")
        st.dataframe(
            filt[
                ["sample_id", "stratum_cn", "primary_category_cn", "item_count", "delivery_delay_days", "cause_cn", "urgency_score", "zh_summary", "zh_translation", "clean_text"]
            ].rename(
                columns={
                    "sample_id": "编号",
                    "stratum_cn": "业务层",
                    "primary_category_cn": "品类",
                    "item_count": "件数",
                    "delivery_delay_days": "延迟天",
                    "cause_cn": "LLM 主根因",
                    "urgency_score": "紧急度",
                    "zh_summary": "工单摘要",
                    "zh_translation": "中文译文",
                    "clean_text": "原始葡语评论",
                }
            ),
            height=340,
            width="stretch",
            hide_index=True,
        )

        # 面试现场实时调用硅基流动 API 演示区
        st.divider()
        st.subheader("⚡ 面试现场实时演示：输入任意差评 → 硅基流动大模型秒级归因")
        presets = {
            "示例1（葡语-拆单少发）": ("家居装饰", "Comprei 2 luminárias iguais mas só chegou 1 unidade na caixa. Já mandei mensagem e ninguém responde!"),
            "示例2（葡语-虚假签收）": ("钟表礼品", "No site consta como entregue há 5 dias mas eu não recebi nada na minha casa! Quero meu dinheiro de volta."),
            "示例3（中文-质量破损）": ("电脑配件", "快递倒是提前两天到了，但拆开一看键盘外壳裂了一大条缝，空格键也卡死，怀疑发了二手退货件！"),
        }
        bcols = st.columns(3)
        if "live_cat" not in st.session_state:
            st.session_state["live_cat"] = "家居装饰"
            st.session_state["live_txt"] = presets["示例1（葡语-拆单少发）"][1]
        for col, (btn_lbl, (p_cat, p_txt)) in zip(bcols, presets.items()):
            if col.button(btn_lbl, width="stretch"):
                st.session_state["live_cat"] = p_cat
                st.session_state["live_txt"] = p_txt

        in_cat = st.text_input("商品品类", value=st.session_state["live_cat"])
        in_txt = st.text_area("输入用户差评原文（支持葡萄牙语 / 英语 / 中文）", value=st.session_state["live_txt"], height=85)

        if st.button("🚀 调用硅基流动 Qwen2.5-7B 实时解析", type="primary"):
            with st.spinner("正在调用硅基流动 API 执行跨语言结构化归因..."):
                try:
                    res = classify_live_review(in_txt, in_cat)
                    rc = res.get("primary_root_cause", "OTHER_OR_UNCLEAR")
                    r1, r2, r3 = st.columns(3)
                    r1.metric("识别主根因", CAUSE_EN_TO_CN.get(rc, rc), rc)
                    r2.metric("紧急处理等级", f"{res.get('urgency_score', 3)} / 5")
                    r3.metric("工单精炼摘要", res.get("zh_summary", ""))
                    st.success(f"**中文译文：** {res.get('zh_translation', '')}\n\n**建议处置动作：** {res.get('suggested_action', '')}")
                except Exception as e:
                    st.error(f"调用失败：{e}")


if __name__ == "__main__":
    main()
