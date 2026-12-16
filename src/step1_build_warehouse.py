"""
Step 1: Olist 真实跨境电商 9 表下载、数据质量审计与 SQLite 数仓构建
================================================================
功能：
1. 自动从公开镜像下载 Olist 完整 9 张 CSV 数据集到 data/raw/（支持断点跳过）
2. 执行系统性数据质量审计（主键唯一性、缺失率、时间口径、跨表一致性），输出 results/data_audit_report.csv
3. 清洗品类映射（补齐未翻译品类 + 中文业务品类）及邮编地理聚合（100万行 -> 唯一邮编维表）
4. 执行 sql/00_schema.sql 建表、批量入库并验证 DWD 订单分析宽表视图 v_order_master
"""

import sqlite3
import time
from pathlib import Path

import pandas as pd
import requests
from tqdm import tqdm

# ============================================================================
# 路径与数据源配置
# ============================================================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"
SCHEMA_SQL_PATH = PROJECT_ROOT / "sql" / "00_schema.sql"
DB_PATH = PROCESSED_DIR / "olist_dw.db"

HF_BASE_URL = (
    "https://huggingface.co/datasets/"
    "miminmoons/olist-ecommerce-for-delivery-and-review-prediction/resolve/main/data"
)

DATASET_FILES = [
    "olist_orders_dataset.csv",
    "olist_order_items_dataset.csv",
    "olist_order_payments_dataset.csv",
    "olist_order_reviews_dataset.csv",
    "olist_customers_dataset.csv",
    "olist_products_dataset.csv",
    "olist_sellers_dataset.csv",
    "olist_geolocation_dataset.csv",
    "product_category_name_translation.csv",
]

# 英文品类 -> 中文规范品类映射（覆盖 Olist 全部 71+2 个真实类目）
CATEGORY_EN_TO_CN = {
    "bed_bath_table": "床品卫浴",
    "health_beauty": "美妆个护",
    "sports_leisure": "运动休闲",
    "furniture_decor": "家居装饰",
    "computers_accessories": "电脑配件",
    "housewares": "家居日用",
    "watches_gifts": "钟表礼品",
    "telephony": "手机通讯",
    "garden_tools": "园艺工具",
    "auto": "汽车用品",
    "toys": "玩具手办",
    "cool_stuff": "潮玩新奇",
    "perfumery": "香水香氛",
    "baby": "母婴用品",
    "electronics": "消费电子",
    "stationery": "文具办公",
    "fashion_bags_accessories": "箱包配饰",
    "pet_shop": "宠物用品",
    "office_furniture": "办公家具",
    "consoles_games": "游戏主机",
    "luggage_accessories": "旅行箱包",
    "construction_tools_construction": "建材工具",
    "home_appliances": "家用电器",
    "musical_instruments": "乐器设备",
    "small_appliances": "厨房小家电",
    "home_construction": "家装建材",
    "books_general_interest": "综合图书",
    "food": "食品零食",
    "furniture_living_room": "客厅家具",
    "home_confort": "舒适家居",
    "audio": "影音设备",
    "drinks": "酒水饮料",
    "market_place": "综合商超",
    "air_conditioning": "空调制冷",
    "books_technical": "专业技术书",
    "kitchen_dining_laundry_garden_furniture": "餐厨卫家具",
    "fashion_shoes": "潮流鞋靴",
    "industry_commerce_and_business": "工业商用",
    "food_drink": "食品饮料",
    "fixed_telephony": "固定电话",
    "art": "艺术文创",
    "home_appliances_2": "大家电",
    "agro_industry_and_commerce": "农工商业",
    "fashion_male_clothing": "男装服饰",
    "signaling_and_security": "安防监控",
    "construction_tools_safety": "劳保安防",
    "christmas_supplies": "节庆用品",
    "costruction_tools_garden": "园艺五金",
    "fashion_underwear_beach": "内衣泳装",
    "furniture_bedroom": "卧室家具",
    "construction_tools_lights": "灯具照明",
    "computers": "电脑整机",
    "tablets_printing_image": "平板与打印",
    "small_appliances_home_oven_and_coffee": "烤箱咖啡机",
    "cine_photo": "摄影器材",
    "dvds_blu_ray": "音像光盘",
    "books_imported": "进口图书",
    "fashio_female_clothing": "女装服饰",
    "party_supplies": "派对用品",
    "music": "音乐制品",
    "furniture_mattress_and_upholstery": "床垫软装",
    "flowers": "鲜花绿植",
    "home_comfort_2": "舒适家居(二类)",
    "fashion_sport": "运动服饰",
    "arts_and_craftmanship": "手工艺品",
    "la_cuisine": "厨具炊具",
    "cds_dvds_musicals": "音乐CD/DVD",
    "fashion_childrens_clothes": "童装服饰",
    "security_and_services": "安全服务",
    "diapers_and_hygiene": "纸尿裤护理",
    "costruction_tools_tools": "五金工具",
    # 原始翻译表缺失的 2 个葡语类目补充
    "pc_gamer": "电竞电脑",
    "kitchen_appliances_food_prep": "料理厨电",
    "unknown": "未知品类",
}

EXTRA_PT_TRANSLATION = {
    "pc_gamer": "pc_gamer",
    "portateis_cozinha_e_food_preparadores_de_alimentos": "kitchen_appliances_food_prep",
}


def download_datasets() -> None:
    """下载 Olist 全部 9 张原始 CSV 文件（已存在则跳过）。"""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    print("\n[1/4] 检查并下载 Olist 9 张原始表...")

    for filename in DATASET_FILES:
        dest = RAW_DIR / filename
        if dest.exists() and dest.stat().st_size > 100:
            print(f"  [跳过] {filename} ({dest.stat().st_size / 1024 / 1024:.2f} MB)")
            continue

        url = f"{HF_BASE_URL}/{filename}"
        for attempt in range(1, 4):
            try:
                resp = requests.get(url, stream=True, timeout=60)
                resp.raise_for_status()
                total = int(resp.headers.get("content-length", 0))
                with open(dest, "wb") as f, tqdm(
                    total=total,
                    unit="B",
                    unit_scale=True,
                    desc=f"  下载 {filename}",
                    leave=False,
                ) as pbar:
                    for chunk in resp.iter_content(chunk_size=65536):
                        if chunk:
                            f.write(chunk)
                            pbar.update(len(chunk))
                print(f"  [完成] {filename} ({dest.stat().st_size / 1024 / 1024:.2f} MB)")
                break
            except Exception as e:
                print(f"  [重试 {attempt}/3] {filename} 下载失败: {e}")
                time.sleep(2 * attempt)
        else:
            raise RuntimeError(f"无法下载 {filename}，请检查网络后重试。")


def load_raw_tables() -> dict[str, pd.DataFrame]:
    """加载 9 张原始 CSV，保持邮编前缀为字符串防丢前导零。"""
    print("\n[2/4] 加载原始 CSV 并执行数据质量审计...")
    tables = {
        "orders": pd.read_csv(RAW_DIR / "olist_orders_dataset.csv"),
        "order_items": pd.read_csv(RAW_DIR / "olist_order_items_dataset.csv"),
        "order_payments": pd.read_csv(RAW_DIR / "olist_order_payments_dataset.csv"),
        "order_reviews": pd.read_csv(RAW_DIR / "olist_order_reviews_dataset.csv"),
        "customers": pd.read_csv(
            RAW_DIR / "olist_customers_dataset.csv",
            dtype={"customer_zip_code_prefix": str},
        ),
        "products": pd.read_csv(RAW_DIR / "olist_products_dataset.csv"),
        "sellers": pd.read_csv(
            RAW_DIR / "olist_sellers_dataset.csv",
            dtype={"seller_zip_code_prefix": str},
        ),
        "geolocation": pd.read_csv(
            RAW_DIR / "olist_geolocation_dataset.csv",
            dtype={"geolocation_zip_code_prefix": str},
        ),
        "category_translation": pd.read_csv(
            RAW_DIR / "product_category_name_translation.csv"
        ),
    }
    return tables


def run_data_audit(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """执行表级审计 + 业务口径异常检查，保存审计报告。"""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pk_map = {
        "orders": ["order_id"],
        "order_items": ["order_id", "order_item_id"],
        "order_payments": ["order_id", "payment_sequential"],
        "order_reviews": ["review_id", "order_id"],
        "customers": ["customer_id"],
        "products": ["product_id"],
        "sellers": ["seller_id"],
        "geolocation": ["geolocation_zip_code_prefix"],
        "category_translation": ["product_category_name"],
    }

    rows = []
    for name, df in tables.items():
        pk_cols = pk_map[name]
        dup_pk = int(df.duplicated(subset=pk_cols).sum())
        null_cells = int(df.isna().sum().sum())
        null_cols = [f"{c}({df[c].isna().sum()})" for c in df.columns if df[c].isna().sum() > 0]
        rows.append(
            {
                "table_name": name,
                "row_count": len(df),
                "col_count": df.shape[1],
                "expected_key": "+".join(pk_cols),
                "duplicate_key_rows": dup_pk,
                "total_null_cells": null_cells,
                "columns_with_nulls": "; ".join(null_cols) if null_cols else "无缺失",
            }
        )

    audit_df = pd.DataFrame(rows)
    audit_path = RESULTS_DIR / "data_audit_report.csv"
    audit_df.to_csv(audit_path, index=False, encoding="utf-8-sig")

    # 打印核心业务口径发现（面试必讲！）
    orders = tables["orders"]
    customers = tables["customers"]
    reviews = tables["order_reviews"]
    items = tables["order_items"]
    payments = tables["order_payments"]
    products = tables["products"]

    n_orders = len(orders)
    n_cust_id = customers["customer_id"].nunique()
    n_cust_unique = customers["customer_unique_id"].nunique()
    repeat_users = (customers.groupby("customer_unique_id").size() > 1).sum()

    delivered_missing_date = orders[
        (orders["order_status"] == "delivered")
        & (orders["order_delivered_customer_date"].isna())
    ]
    min_ts = orders["order_purchase_timestamp"].min()
    max_ts = orders["order_purchase_timestamp"].max()

    dup_review_orders = reviews["order_id"].duplicated().sum()
    dup_review_ids = reviews["review_id"].duplicated().sum()
    bad_reviews_with_text = reviews[
        (reviews["review_score"].isin([1, 2]))
        & (reviews["review_comment_message"].notna())
        & (reviews["review_comment_message"].astype(str).str.strip() != "")
    ]

    # GMV 口径差异审计
    item_gmv = (items["price"] + items["freight_value"]).sum()
    pay_gmv = payments["payment_value"].sum()

    # 品类翻译覆盖审计
    trans_set = set(tables["category_translation"]["product_category_name"])
    prod_cats = set(products["product_category_name"].dropna())
    unmapped_cats = sorted(prod_cats - trans_set)

    print("\n================ 原始数据质量审计核心发现 ================")
    print(audit_df[["table_name", "row_count", "duplicate_key_rows", "total_null_cells"]].to_string(index=False))
    print("\n[关键业务口径陷阱核查]")
    print(f"  1. 时间跨度：{min_ts} ~ {max_ts}（总订单 {n_orders:,} 笔）")
    print(
        f"  2. 真实用户口径：customer_id={n_cust_id:,}（每单生成新ID），"
        f"customer_unique_id={n_cust_unique:,}（多单复购用户仅 {repeat_users:,} 人，占比 {repeat_users/n_cust_unique:.2%}）"
    )
    print(f"  3. 履约缺失异常：status='delivered' 但签收时间为空的订单 = {len(delivered_missing_date)} 笔")
    print(
        f"  4. 评价多对多现象：一单多评 {dup_review_orders} 条，多单共享 review_id {dup_review_ids} 条；"
        f"带文本的 1-2 星差评共 {len(bad_reviews_with_text):,} 条（大模型挖掘核心语料）"
    )
    print(
        f"  5. GMV 双口径核对：明细口径(price+freight)={item_gmv:,.2f} BRL vs "
        f"支付口径(payment_value)={pay_gmv:,.2f} BRL（差异 {pay_gmv - item_gmv:+,.2f} BRL，源于取消单/优惠券/拆单）"
    )
    print(
        f"  6. 品类缺失/未翻译：商品类目为空 {products['product_category_name'].isna().sum()} 个，"
        f"翻译表漏映射类目 {len(unmapped_cats)} 个 -> {unmapped_cats}"
    )
    print(f"  -> 审计明细已导出：{audit_path}")
    return audit_df


def build_sqlite_warehouse(tables: dict[str, pd.DataFrame]) -> None:
    """清洗维度表并构建 SQLite 数仓 olist_dw.db。"""
    print("\n[3/4] 清洗数据并写入 SQLite 数仓 (olist_dw.db)...")
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    # 1. 补全品类映射表（葡 -> 英 -> 中）
    cat_trans = tables["category_translation"].copy()
    extra_rows = pd.DataFrame(
        [
            {"product_category_name": pt, "product_category_name_english": en}
            for pt, en in EXTRA_PT_TRANSLATION.items()
        ]
    )
    cat_trans = pd.concat([cat_trans, extra_rows], ignore_index=True).drop_duplicates(
        subset=["product_category_name"]
    )
    cat_trans["product_category_name_chinese"] = (
        cat_trans["product_category_name_english"].map(CATEGORY_EN_TO_CN).fillna("其他品类")
    )

    # 2. 为商品表补充英文 & 中文规范品类
    products = tables["products"].copy()
    pt_to_en = dict(
        zip(cat_trans["product_category_name"], cat_trans["product_category_name_english"])
    )
    products["product_category_en"] = (
        products["product_category_name"].map(pt_to_en).fillna("unknown")
    )
    products["product_category_cn"] = (
        products["product_category_en"].map(CATEGORY_EN_TO_CN).fillna("未知品类")
    )
    products = products[
        [
            "product_id",
            "product_category_name",
            "product_category_en",
            "product_category_cn",
            "product_name_lenght",
            "product_description_lenght",
            "product_photos_qty",
            "product_weight_g",
            "product_length_cm",
            "product_height_cm",
            "product_width_cm",
        ]
    ]

    # 3. 聚合地理邮编维度表（100万行 -> 约 1.9 万唯一邮编，取中位数抗离群经纬度）
    geo = tables["geolocation"].copy()
    dim_geo = (
        geo.groupby("geolocation_zip_code_prefix", as_index=False)
        .agg(
            geolocation_lat=("geolocation_lat", "median"),
            geolocation_lng=("geolocation_lng", "median"),
            geolocation_city=("geolocation_city", "first"),
            geolocation_state=("geolocation_state", "first"),
        )
    )
    print(f"  地理表去重聚合：{len(geo):,} 行 -> {len(dim_geo):,} 个唯一邮编")

    # 4. 评价表清洗文本中的多余换行符保留原意
    reviews = tables["order_reviews"].copy()
    for col in ["review_comment_title", "review_comment_message"]:
        reviews[col] = reviews[col].where(reviews[col].notna(), None)

    # 5. 执行 DDL 建表 + 批量写入
    if DB_PATH.exists():
        DB_PATH.unlink()

    schema_sql = SCHEMA_SQL_PATH.read_text(encoding="utf-8")
    conn = sqlite3.connect(DB_PATH)
    try:
        conn.executescript(schema_sql)

        load_plan = [
            ("customers", tables["customers"]),
            ("orders", tables["orders"]),
            ("order_items", tables["order_items"]),
            ("order_payments", tables["order_payments"]),
            ("order_reviews", reviews),
            ("products", products),
            ("sellers", tables["sellers"]),
            ("category_translation", cat_trans),
            ("dim_geolocation", dim_geo),
        ]
        for tbl_name, df in load_plan:
            df.to_sql(tbl_name, conn, if_exists="append", index=False, chunksize=10000)
            print(f"  [入库] {tbl_name:<22s} -> {len(df):>8,} 行")

        conn.commit()
    finally:
        conn.close()


def verify_warehouse() -> None:
    """验证 SQLite 数仓及 DWD 宽表视图 v_order_master 的完整性与正确性。"""
    print("\n[4/4] 验证 SQLite 数仓与 DWD 分析宽表视图 (v_order_master)...")
    conn = sqlite3.connect(DB_PATH)
    try:
        q = """
        SELECT
            COUNT(*) AS total_orders,
            COUNT(DISTINCT customer_unique_id) AS unique_users,
            SUM(CASE WHEN order_status = 'delivered' THEN 1 ELSE 0 END) AS delivered_orders,
            ROUND(SUM(CASE WHEN order_status = 'delivered' THEN order_gmv ELSE 0 END), 2) AS delivered_gmv,
            SUM(CASE WHEN order_status = 'delivered' AND is_delayed = 1 THEN 1 ELSE 0 END) AS delayed_orders,
            SUM(CASE WHEN review_score IS NOT NULL THEN 1 ELSE 0 END) AS reviewed_orders,
            SUM(CASE WHEN is_bad_review = 1 THEN 1 ELSE 0 END) AS bad_review_orders,
            SUM(CASE WHEN is_bad_review = 1 AND has_review_text = 1 THEN 1 ELSE 0 END) AS bad_review_with_text
        FROM v_order_master;
        """
        summary = pd.read_sql_query(q, conn)
        print("\n[v_order_master 订单分析宽表核心核验指标]")
        for col in summary.columns:
            val = summary.loc[0, col]
            if isinstance(val, float):
                print(f"  {col:<24s}: {val:,.2f}")
            else:
                print(f"  {col:<24s}: {val:,}")

        db_size_mb = DB_PATH.stat().st_size / 1024 / 1024
        print(f"\n[OK] 数仓构建成功：{DB_PATH} ({db_size_mb:.2f} MB)")
    finally:
        conn.close()


if __name__ == "__main__":
    download_datasets()
    raw_tables = load_raw_tables()
    run_data_audit(raw_tables)
    build_sqlite_warehouse(raw_tables)
    verify_warehouse()
