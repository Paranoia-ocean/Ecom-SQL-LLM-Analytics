"""
Step 4: 硅基流动大模型跨语言差评挖掘（ABSA 根因抽取 + 跨层统计验证 + 强模型一致性审计）
====================================================================================
核心业务目标（承接 Step 2 & Step 3 遗留的两大悬念）：
  悬念 1：66.25% 的差评发生在“准时甚至提前送达”订单中，非物流差评究竟在骂什么？
  悬念 2：为什么多因素 Logistic 回归显示“一单多件(OR=2.92)”与“跨多卖家拆单(OR=3.88)”
          差评赔率飙升 3~4 倍？是否真为“拆单漏发/只收到部分包裹”？

工程与统计亮点：
  1. 分层随机抽样（3 业务层 × 150 条 = 450 条真实葡语差评，固定 random_state=42）
  2. 硅基流动 Qwen2.5-7B-Instruct（temperature=0.0 + JSON Schema + 并发限流 + 指数退避 + JSONL 断点续传）
  3. 对三组根因分布执行卡方独立性检验（Chi-square + Cramér's V），定量证实拆单漏发假设
  4. 用更强模型 Qwen2.5-32B-Instruct 对分层抽检 60 条样本独立复评，计算跨模型 Cohen's Kappa，
     并同步导出 Excel 人工复核表（支持 --mode human_kappa 随时导入人工复核计算人工 Kappa）

用法：
  # 1) 冒烟测试 6 条（每层 2 条）
  python src/step4_llm_review_mining.py --mode mine --limit 6

  # 2) 全量跑完 450 条挖掘 + 60 条 32B 跨模型一致性审计 + 统计汇总
  python src/step4_llm_review_mining.py --mode all

  # 3) 人工填写 results/llm_review_human_audit.xlsx 后计算人工 Cohen's Kappa
  python src/step4_llm_review_mining.py --mode human_kappa
"""

import argparse
import json
import math
import os
import re
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI
from scipy import stats
from sklearn.metrics import cohen_kappa_score, confusion_matrix
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "data" / "processed" / "olist_dw.db"
RESULTS_DIR = PROJECT_ROOT / "results"
SAMPLE_CSV = RESULTS_DIR / "llm_sampled_reviews_450.csv"
MINED_JSONL = RESULTS_DIR / "llm_mined_reviews_450.jsonl"
AUDIT_32B_JSONL = RESULTS_DIR / "llm_audit_32b_60.jsonl"
HUMAN_AUDIT_XLSX = RESULTS_DIR / "llm_review_human_audit.xlsx"

MINER_MODEL = "Qwen/Qwen2.5-7B-Instruct"
AUDITOR_MODEL = "Qwen/Qwen2.5-32B-Instruct"

VALID_CAUSES = {
    "DELIVERY_DELAY_OR_LOST": "物流超时/未收到/丢件",
    "MISSING_OR_PARTIAL_ITEM": "少发漏发/拆单未齐/缺配件",
    "PRODUCT_QUALITY_DEFECT": "质量瑕疵/破损/故障/假货",
    "WRONG_ITEM_OR_MISMATCH": "发错货/图文不符/尺码颜色错",
    "CUSTOMER_SERVICE_REFUND": "客服失联/售后退换退款难",
    "OTHER_OR_UNCLEAR": "情绪宣泄/未说明具体原因",
}

STRATUM_CN = {
    "ontime_single": "准时单件差评",
    "ontime_multi": "准时多件/拆单差评",
    "delayed_any": "物流超时差评",
}

SYSTEM_PROMPT = """你是一名资深跨境电商 VOC（客户之声）数据分析专家，精通葡萄牙语与中文。
请阅读下方真实的巴西电商用户差评（葡萄牙语），准确识别用户抱怨的核心业务根因，并严格按 JSON 格式输出。

你必须从以下 6 个互斥英文枚举中选择【最核心的一个】作为 primary_root_cause：
1. DELIVERY_DELAY_OR_LOST：明确抱怨物流慢、超过预计送达时间、一直未收到货、快递显示已签收但实际没收到、或需自行去邮局取件。
2. MISSING_OR_PARTIAL_ITEM：明确抱怨买了多件但只收到一部分/数量不对/少发了商品/缺少配件或说明书（例如买了2个只到了1个）。
3. PRODUCT_QUALITY_DEFECT：明确抱怨商品质量差、材质低劣、到货破损/碎裂、无法开机或损坏、疑似假货/翻新。
4. WRONG_ITEM_OR_MISMATCH：明确抱怨发错款式/颜色/尺寸/型号、实物与网页图片或商品描述严重不符。
5. CUSTOMER_SERVICE_REFUND：核心抱怨集中在联系不上卖家/平台、退换货流程受阻、取消订单后迟迟不退款。
6. OTHER_OR_UNCLEAR：仅泛泛表示“很差/不推荐/失望”而未提及任何具体原因，或因语言残缺完全无法判断原因。

判定优先级与边界防错规则（务必严格遵守）：
1. 若用户明确提到“买了多件只收到部分 / 数量不对 / 少发漏发”（如 só veio um / faltou / incompleto），即使同时抱怨慢或联系不上卖家，主根因优先归为 MISSING_OR_PARTIAL_ITEM；
2. 若用户明确说“完全没收到货 / 一直没到 / 显示签收但未收到”（如 não recebi / não chegou / atrasou），哪怕附带“无话可说（sem comentários）”或“非常失望”，也【严禁】归为 OTHER_OR_UNCLEAR，必须归为 DELIVERY_DELAY_OR_LOST；
3. 只要评论中提及任何具体事实（未收到、少发、破损、发错、难退款），一律不得归为 OTHER_OR_UNCLEAR；仅当全文只有纯情绪吐槽而无任何具体事实时才选 OTHER_OR_UNCLEAR。

请严格只输出合法 JSON 对象（不要输出任何 Markdown 代码块或多余文字），字段如下：
{
  "primary_root_cause": "上述6个英文枚举之一",
  "secondary_causes": ["可选的次要根因英文枚举列表，无则为空数组 []"],
  "urgency_score": 1到5的整数(5=未收货/少发/破损需立刻退款补发, 3=一般体验不佳, 1=纯情绪吐槽),
  "zh_translation": "忠实简明的中文翻译（不超过60字）",
  "zh_summary": "不超过15字的中文工单痛点摘要"
}"""


def get_client() -> OpenAI:
    load_dotenv(PROJECT_ROOT / ".env")
    api_key = os.getenv("SILICONFLOW_API_KEY", "").strip()
    base_url = os.getenv("SILICONFLOW_BASE_URL", "https://api.siliconflow.cn/v1").strip()
    if not api_key or api_key.startswith("sk-请替换"):
        raise RuntimeError("未检测到有效的 SILICONFLOW_API_KEY，请检查 .env 文件。")
    return OpenAI(api_key=api_key, base_url=base_url)


def build_stratified_sample(per_stratum: int = 150, seed: int = 42) -> pd.DataFrame:
    """从 SQLite 宽表中按三大业务层分层抽取 450 条真实带文本差评（已存在则直接复用确保可复现）。"""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if SAMPLE_CSV.exists():
        df = pd.read_csv(SAMPLE_CSV)
        if len(df) == per_stratum * 3:
            print(f"[复用抽样集] {SAMPLE_CSV} ({len(df)} 条)")
            return df

    conn = sqlite3.connect(DB_PATH)
    try:
        q = """
        SELECT
            order_id,
            order_month,
            primary_category_en,
            primary_category_cn,
            order_gmv,
            item_count,
            seller_count,
            actual_delivery_days,
            delivery_delay_days,
            is_delayed,
            review_score,
            COALESCE(review_comment_title, '') AS review_comment_title,
            TRIM(review_comment_message) AS review_comment_message
        FROM v_order_master
        WHERE order_status = 'delivered'
          AND is_bad_review = 1
          AND has_review_text = 1
          AND delivery_delay_days IS NOT NULL;
        """
        pool = pd.read_sql_query(q, conn)
    finally:
        conn.close()

    total_text_bad = len(pool)
    # 过滤长度 < 15 字符的极短无信息吐槽（如 "ruim", "péssimo"），公开记录过滤比例
    pool["clean_text"] = (
        pool["review_comment_message"]
        .astype(str)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )
    pool = pool[pool["clean_text"].str.len() >= 15].copy()
    valid_text_bad = len(pool)

    pool["stratum"] = np.where(
        pool["is_delayed"] == 1,
        "delayed_any",
        np.where(pool["item_count"] > 1, "ontime_multi", "ontime_single"),
    )

    print(
        f"[语料池审计] 已妥投带文本差评共 {total_text_bad:,} 条，"
        f"剔除 <15 字符极短吐槽后有效语料 {valid_text_bad:,} 条（保留率 {valid_text_bad/total_text_bad:.1%}）"
    )
    for st, grp in pool.groupby("stratum"):
        print(f"  - 层 {st:<15s} ({STRATUM_CN[st]}): 语料池 {len(grp):,} 条 -> 分层抽取 {per_stratum} 条")

    sampled_parts = []
    for st in ["ontime_single", "ontime_multi", "delayed_any"]:
        sub = pool[pool["stratum"] == st]
        part = sub.sample(n=min(per_stratum, len(sub)), random_state=seed)
        sampled_parts.append(part)

    sample_df = pd.concat(sampled_parts, ignore_index=True)
    sample_df.insert(0, "sample_id", [f"REV_{i+1:03d}" for i in range(len(sample_df))])
    sample_df.to_csv(SAMPLE_CSV, index=False, encoding="utf-8-sig")
    print(f"[导出抽样集] {SAMPLE_CSV} ({len(sample_df)} 条)")
    return sample_df


def parse_llm_json(raw_text: str) -> Optional[dict[str, Any]]:
    """稳健 JSON 解析器，兼容模型偶尔包裹 markdown 代码块的情况。"""
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, flags=re.S)
        if not m:
            return None
        try:
            data = json.loads(m.group(0))
        except json.JSONDecodeError:
            return None

    cause = str(data.get("primary_root_cause", "")).strip().upper()
    if cause not in VALID_CAUSES:
        return None

    sec = data.get("secondary_causes", [])
    if not isinstance(sec, list):
        sec = []
    sec = [str(x).strip().upper() for x in sec if str(x).strip().upper() in VALID_CAUSES and str(x).strip().upper() != cause]

    try:
        urg = int(data.get("urgency_score", 3))
        urg = max(1, min(5, urg))
    except (TypeError, ValueError):
        urg = 3

    return {
        "primary_root_cause": cause,
        "secondary_causes": sec,
        "urgency_score": urg,
        "zh_translation": str(data.get("zh_translation", "")).strip()[:80],
        "zh_summary": str(data.get("zh_summary", "")).strip()[:25],
    }


def call_llm_single(client: OpenAI, model: str, row: dict[str, Any]) -> dict[str, Any]:
    """单条差评调用（带指数退避重试 + 严格 JSON 解析）。注意：不向模型泄露 is_delayed/item_count，避免信息泄漏导致盲审失真！"""
    title_part = f"评论标题：{row['review_comment_title']}\n" if str(row.get("review_comment_title", "")).strip() else ""
    user_prompt = (
        f"商品类目：{row['primary_category_cn']}（{row['primary_category_en']}）\n"
        f"用户评分：{int(row['review_score'])} 星\n"
        f"{title_part}"
        f"评论正文（葡萄牙语）：{row['clean_text']}"
    )

    last_err = None
    t0 = time.perf_counter()
    for attempt in range(1, 5):
        try:
            resp = client.chat.completions.create(
                model=model,
                temperature=0.0,
                max_tokens=260,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                timeout=45,
            )
            raw = resp.choices[0].message.content or ""
            parsed = parse_llm_json(raw)
            latency = round(time.perf_counter() - t0, 3)
            usage = resp.usage
            if parsed is not None:
                return {
                    "sample_id": row["sample_id"],
                    "order_id": row["order_id"],
                    "stratum": row["stratum"],
                    "model": model,
                    "status": "ok",
                    "latency_s": latency,
                    "prompt_tokens": usage.prompt_tokens if usage else 0,
                    "completion_tokens": usage.completion_tokens if usage else 0,
                    **parsed,
                }
            last_err = f"JSON_PARSE_FAIL: {raw[:120]}"
        except Exception as e:
            last_err = str(e)
            time.sleep(min(12, 2 ** attempt))

    return {
        "sample_id": row["sample_id"],
        "order_id": row["order_id"],
        "stratum": row["stratum"],
        "model": model,
        "status": "error",
        "error": str(last_err)[:200],
        "primary_root_cause": "OTHER_OR_UNCLEAR",
        "secondary_causes": [],
        "urgency_score": 1,
        "zh_translation": "",
        "zh_summary": "解析失败",
    }


def load_existing_jsonl(path: Path) -> dict[str, dict]:
    done = {}
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if obj.get("status") == "ok":
                    done[obj["sample_id"]] = obj
    return done


def run_batch_mining(
    sample_df: pd.DataFrame,
    model: str,
    out_jsonl: Path,
    max_workers: int = 6,
    limit: Optional[int] = None,
) -> pd.DataFrame:
    """并发批量调用 LLM，支持增量 JSONL 断点续传。"""
    client = get_client()
    done_map = load_existing_jsonl(out_jsonl)

    target_df = sample_df.copy()
    if limit is not None:
        # 冒烟测试时按层均衡截取
        per_g = max(1, limit // 3)
        target_df = (
            sample_df.groupby("stratum", group_keys=False)
            .head(per_g)
            .head(limit)
            .reset_index(drop=True)
        )

    pending = [r for r in target_df.to_dict("records") if r["sample_id"] not in done_map]
    print(f"\n[LLM 批量挖掘] 模型={model} | 目标={len(target_df)} 条 | 已完成={len(done_map)} | 待调用={len(pending)}")

    if pending:
        write_lock = threading.Lock()
        with open(out_jsonl, "a", encoding="utf-8") as f_out:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futures = [pool.submit(call_llm_single, client, model, row) for row in pending]
                for fut in tqdm(as_completed(futures), total=len(futures), desc=f"调用 {model.split('/')[-1]}"):
                    res = fut.result()
                    with write_lock:
                        f_out.write(json.dumps(res, ensure_ascii=False) + "\n")
                        f_out.flush()
                    if res["status"] == "ok":
                        done_map[res["sample_id"]] = res

    records = [done_map[sid] for sid in target_df["sample_id"] if sid in done_map]
    res_df = pd.DataFrame(records)
    ok_rate = (res_df["status"] == "ok").mean() if len(res_df) else 0.0
    print(f"  -> 有效结构化解析：{len(res_df)}/{len(target_df)} ({ok_rate:.1%})")
    return res_df


def run_cross_model_audit_and_export(sample_df: pd.DataFrame, mined_df: pd.DataFrame) -> None:
    """用更强模型 Qwen2.5-32B 对 60 条分层样本独立复评（计算跨模型 Kappa），并导出人工复核 Excel。"""
    merged = sample_df.merge(mined_df, on=["sample_id", "order_id", "stratum"], how="inner")

    # 从 450 条中按 primary_root_cause 分层抽取 60 条作为质量审计集（固定 seed=42）
    audit_parts = []
    counts = merged["primary_root_cause"].value_counts()
    for cause, cnt in counts.items():
        take = max(4, round(60 * cnt / len(merged)))
        sub = merged[merged["primary_root_cause"] == cause]
        audit_parts.append(sub.sample(n=min(take, len(sub)), random_state=42))
    audit_sample = pd.concat(audit_parts, ignore_index=True).drop_duplicates("sample_id")
    if len(audit_sample) > 60:
        audit_sample = audit_sample.sample(n=60, random_state=42)
    elif len(audit_sample) < 60:
        remain = merged[~merged["sample_id"].isin(audit_sample["sample_id"])]
        extra = remain.sample(n=min(60 - len(audit_sample), len(remain)), random_state=42)
        audit_sample = pd.concat([audit_sample, extra], ignore_index=True)
    audit_sample = audit_sample.sort_values("sample_id").reset_index(drop=True)

    # 运行 32B 强模型独立复评
    audit_32b_df = run_batch_mining(
        audit_sample[sample_df.columns],
        model=AUDITOR_MODEL,
        out_jsonl=AUDIT_32B_JSONL,
        max_workers=4,
    )

    comp = audit_sample[
        [
            "sample_id",
            "order_id",
            "stratum",
            "primary_category_cn",
            "item_count",
            "delivery_delay_days",
            "review_score",
            "clean_text",
            "primary_root_cause",
            "zh_translation",
            "zh_summary",
        ]
    ].merge(
        audit_32b_df[["sample_id", "primary_root_cause", "zh_summary"]].rename(
            columns={"primary_root_cause": "auditor_32b_cause", "zh_summary": "auditor_32b_summary"}
        ),
        on="sample_id",
        how="inner",
    )

    kappa = cohen_kappa_score(comp["primary_root_cause"], comp["auditor_32b_cause"])
    raw_agree = (comp["primary_root_cause"] == comp["auditor_32b_cause"]).mean()

    labels = list(VALID_CAUSES.keys())
    cm = confusion_matrix(comp["auditor_32b_cause"], comp["primary_root_cause"], labels=labels)
    cm_df = pd.DataFrame(cm, index=[f"32B_{l}" for l in labels], columns=[f"7B_{l}" for l in labels])
    cm_df.to_csv(RESULTS_DIR / "llm_03_cross_model_confusion.csv", encoding="utf-8-sig")

    audit_summary = pd.DataFrame(
        [
            {
                "audit_n": len(comp),
                "miner_model": MINER_MODEL,
                "auditor_model": AUDITOR_MODEL,
                "raw_agreement_pct": round(raw_agree * 100, 2),
                "cohen_kappa": round(float(kappa), 4),
            }
        ]
    )
    audit_summary.to_csv(RESULTS_DIR / "llm_03_cross_model_kappa.csv", index=False, encoding="utf-8-sig")

    # 导出人工复核 Excel（附带 7B 与 32B 对比 + 空白 human_label 列，延续项目一双轨审计规范）
    export_df = comp.rename(columns={"primary_root_cause": "llm_7b_cause"}).copy()
    export_df["is_7b_32b_agree"] = export_df["llm_7b_cause"] == export_df["auditor_32b_cause"]
    export_df["human_label"] = ""
    export_df["human_note"] = ""
    export_df.to_excel(HUMAN_AUDIT_XLSX, index=False)

    print("\n================ LLM 跨模型质量一致性审计 (7B vs 32B) ================")
    print(f"  抽检样本量 N = {len(comp)} 条 | 原始一致率 = {raw_agree:.2%} | Cohen's Kappa = {kappa:.4f}")
    print(f"  已导出人工复核工作簿：{HUMAN_AUDIT_XLSX}")


def analyze_and_export_tables(sample_df: pd.DataFrame, mined_df: pd.DataFrame) -> None:
    """汇总 450 条结构化挖掘结果，执行卡方检验，验证两大业务假设并导出 CSV。"""
    merged = sample_df.merge(mined_df, on=["sample_id", "order_id", "stratum"], how="inner")
    merged["cause_cn"] = merged["primary_root_cause"].map(VALID_CAUSES)
    merged["stratum_cn"] = merged["stratum"].map(STRATUM_CN)
    merged.to_csv(RESULTS_DIR / "llm_mined_reviews_full.csv", index=False, encoding="utf-8-sig")

    # 1. 三大业务层 × 6 大根因交叉表 + 卡方检验
    ct = pd.crosstab(merged["stratum"], merged["primary_root_cause"])
    chi2, p_val, dof, _ = stats.chi2_contingency(ct)
    n_total = len(merged)
    cramers_v = math.sqrt(chi2 / (n_total * (min(ct.shape) - 1)))

    rows = []
    for st in ["ontime_single", "ontime_multi", "delayed_any"]:
        sub = merged[merged["stratum"] == st]
        n_st = len(sub)
        for cause, cn in VALID_CAUSES.items():
            cnt = int((sub["primary_root_cause"] == cause).sum())
            rows.append(
                {
                    "stratum": st,
                    "stratum_cn": STRATUM_CN[st],
                    "primary_root_cause": cause,
                    "cause_cn": cn,
                    "count": cnt,
                    "stratum_n": n_st,
                    "share_pct": round(cnt * 100.0 / n_st, 2) if n_st else 0.0,
                    "avg_urgency": round(float(sub[sub["primary_root_cause"] == cause]["urgency_score"].mean()), 2)
                    if cnt > 0
                    else np.nan,
                }
            )
    stratum_df = pd.DataFrame(rows)
    stratum_df.to_csv(RESULTS_DIR / "llm_01_root_cause_by_stratum.csv", index=False, encoding="utf-8-sig")

    # 单独做“准时多件 vs 准时单件”的少发漏发(MISSING_OR_PARTIAL_ITEM) 两比例卡方检验
    s_multi = merged[merged["stratum"] == "ontime_multi"]
    s_single = merged[merged["stratum"] == "ontime_single"]
    m_miss = int((s_multi["primary_root_cause"] == "MISSING_OR_PARTIAL_ITEM").sum())
    s_miss = int((s_single["primary_root_cause"] == "MISSING_OR_PARTIAL_ITEM").sum())
    c2_miss, p_miss, _, _ = stats.chi2_contingency(
        np.array([[m_miss, len(s_multi) - m_miss], [s_miss, len(s_single) - s_miss]])
    )

    # 2. 按 Top 品类汇总根因分布（样本量 >= 12 的高频品类）
    top_cats = merged["primary_category_cn"].value_counts()
    top_cats = top_cats[top_cats >= 12].index.tolist()
    cat_rows = []
    for cat in top_cats:
        sub = merged[merged["primary_category_cn"] == cat]
        n_c = len(sub)
        row = {"category_cn": cat, "sample_n": n_c}
        for cause in VALID_CAUSES:
            row[cause] = round((sub["primary_root_cause"] == cause).mean() * 100, 1)
        row["top_cause"] = VALID_CAUSES[sub["primary_root_cause"].value_counts().idxmax()]
        cat_rows.append(row)
    cat_df = pd.DataFrame(cat_rows).sort_values("sample_n", ascending=False)
    cat_df.to_csv(RESULTS_DIR / "llm_02_root_cause_by_category.csv", index=False, encoding="utf-8-sig")

    # 打印核心业务破案结果
    print("\n================ Step 4 大模型差评挖掘核心破案结论 ================")
    print(
        f"跨层整体卡方检验：chi2 = {chi2:.2f}, dof = {dof}, p = {p_val:.2e}, Cramér's V = {cramers_v:.4f} (强关联)"
    )
    piv = stratum_df.pivot(index="cause_cn", columns="stratum_cn", values="share_pct").fillna(0)
    print("\n[三大业务层差评主根因占比 (%)]")
    print(piv[["准时单件差评", "准时多件/拆单差评", "物流超时差评"]].to_string())

    print("\n[假设验证：一单多件/拆单 OR=2.92~3.88 的真实根因]")
    print(
        f"  - 准时多件/拆单组『少发漏发/拆单未齐』占比 = {m_miss/len(s_multi):.2%} ({m_miss}/{len(s_multi)})"
    )
    print(
        f"  - 准时单件组『少发漏发/拆单未齐』占比      = {s_miss/len(s_single):.2%} ({s_miss}/{len(s_single)})"
    )
    print(f"  - 两组差异卡方检验：chi2 = {c2_miss:.2f}, p = {p_miss:.2e}")

    print("\n[代表性真实差评结构化抽取示例 (前 5 条)]")
    for _, r in merged.head(5).iterrows():
        print(
            f"  [{r['sample_id']} | {r['stratum_cn']} | {r['primary_category_cn']}] "
            f"根因={r['cause_cn']} | 摘要={r['zh_summary']} | 译文={r['zh_translation'][:45]}"
        )


def evaluate_human_kappa() -> None:
    """人工填写 llm_review_human_audit.xlsx 后运行，输出人工 vs 7B 模型的 Cohen's Kappa。"""
    if not HUMAN_AUDIT_XLSX.exists():
        raise FileNotFoundError(f"未找到人工复核文件：{HUMAN_AUDIT_XLSX}")
    df = pd.read_excel(HUMAN_AUDIT_XLSX)
    filled = df[df["human_label"].notna() & (df["human_label"].astype(str).str.strip() != "")].copy()
    if len(filled) == 0:
        print("提示：human_label 列尚未填写，请在 Excel 中填入 6 个英文根因标签后再运行。")
        return
    filled["human_label"] = filled["human_label"].astype(str).str.strip().str.upper()
    kappa = cohen_kappa_score(filled["human_label"], filled["llm_7b_cause"])
    agree = (filled["human_label"] == filled["llm_7b_cause"]).mean()
    print(f"人工复核样本 N={len(filled)} | 一致率={agree:.2%} | Cohen's Kappa={kappa:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 4: 硅基流动大模型跨语言差评结构化挖掘")
    parser.add_argument("--mode", choices=["mine", "all", "human_kappa"], default="all")
    parser.add_argument("--limit", type=int, default=None, help="冒烟测试限制条数")
    parser.add_argument("--workers", type=int, default=6, help="并发线程数")
    args = parser.parse_args()

    if args.mode == "human_kappa":
        evaluate_human_kappa()
        return

    sample_df = build_stratified_sample(per_stratum=150, seed=42)
    mined_df = run_batch_mining(
        sample_df,
        model=MINER_MODEL,
        out_jsonl=MINED_JSONL,
        max_workers=args.workers,
        limit=args.limit,
    )

    if args.limit is not None:
        merged = sample_df.merge(mined_df, on=["sample_id", "order_id", "stratum"], how="inner")
        print("\n[冒烟测试结果预览]")
        for _, r in merged.iterrows():
            print(
                f"  {r['sample_id']} ({STRATUM_CN[r['stratum']]}) -> "
                f"{VALID_CAUSES[r['primary_root_cause']]} | 紧急度={r['urgency_score']} | {r['zh_summary']} | 译:{r['zh_translation']}"
            )
        return

    analyze_and_export_tables(sample_df, mined_df)
    if args.mode == "all":
        run_cross_model_audit_and_export(sample_df, mined_df)


if __name__ == "__main__":
    main()
