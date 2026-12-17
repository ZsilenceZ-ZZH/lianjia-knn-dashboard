# -*- coding: utf-8 -*-
"""链家租房数据分析平台 · Streamlit 5 Tab（实验6）

运行：streamlit run app.py
数据：根目录 lianjia.db（listings / listings_fts / listings_fts_tri），
      ipynb/lianjia_sample.csv（回退数据源），outputs/ 下的结果表。
"""
import os
import sqlite3
import time

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="链家租房数据分析平台 · 实验6", page_icon="🏠", layout="wide")

BASE = os.path.dirname(os.path.abspath(__file__))


def _first(*rels):
    for r in rels:
        p = os.path.join(BASE, r)
        if os.path.exists(p):
            return p
    return None


DB_PATH = _first("lianjia.db", os.path.join("outputs", "lianjia.db"))
CSV_PATH = _first(os.path.join("ipynb", "lianjia_sample.csv"),
                  os.path.join("notebooks", "lianjia_sample.csv"),
                  "lianjia_sample.csv")
OUT_DIR = os.path.join(BASE, "outputs")
FIG_DIR = os.path.join(BASE, "figures")


@st.cache_data(show_spinner=False)
def load_listings():
    """优先从 SQLite 的 listings 表读；没有 db 时回退读 CSV。"""
    if DB_PATH and os.path.exists(DB_PATH):
        con = sqlite3.connect(DB_PATH)
        d = pd.read_sql_query("SELECT * FROM listings", con)
        con.close()
        if "log_rent" in d.columns:
            d = d.drop(columns=["log_rent"])
        return d
    return pd.read_csv(CSV_PATH)


@st.cache_data(show_spinner=False)
def read_out(name):
    p = os.path.join(OUT_DIR, name)
    if os.path.exists(p):
        return pd.read_csv(p)
    return None


@st.cache_resource(show_spinner=False)
def build_index():
    """标准化 + KNN 索引（全体候选集上 fit）。"""
    d = load_listings().dropna(subset=["area", "monthly_rent"]).reset_index(drop=True)
    X = d[["area", "monthly_rent"]].to_numpy(dtype="float64")
    scaler = StandardScaler().fit(X)
    nn = NearestNeighbors(n_neighbors=11, metric="euclidean").fit(scaler.transform(X))
    return d, scaler, nn


@st.cache_data(show_spinner=False)
def fts_search(table, keyword, limit=20):
    """FTS5 检索，返回 (命中数, 耗时ms, 结果表)。"""
    con = sqlite3.connect(DB_PATH)
    try:
        t0 = time.perf_counter()
        n = con.execute(f"SELECT COUNT(*) FROM {table} WHERE {table} MATCH ?", (keyword,)).fetchone()[0]
        t_fts = (time.perf_counter() - t0) * 1000
        rows = con.execute(
            f"SELECT l.id, l.city, l.community, l.district, l.bedrooms, l.area, l.monthly_rent, l.unit_price "
            f"FROM {table} JOIN listings l ON l.rowid = {table}.rowid "
            f"WHERE {table} MATCH ? LIMIT {limit}", (keyword,)).fetchall()
        cols = ["id", "city", "community", "district", "bedrooms", "area", "monthly_rent", "unit_price"]
        return n, t_fts, pd.DataFrame(rows, columns=cols)
    finally:
        con.close()


@st.cache_data(show_spinner=False)
def like_search(keyword):
    con = sqlite3.connect(DB_PATH)
    try:
        t0 = time.perf_counter()
        n = con.execute("SELECT COUNT(*) FROM listings WHERE community LIKE ? OR district LIKE ?",
                        (f"%{keyword}%", f"%{keyword}%")).fetchone()[0]
        t_like = (time.perf_counter() - t0) * 1000
        return n, t_like
    finally:
        con.close()


# ---------------------------------------------------------------- 数据与侧边栏
df_all = load_listings()

st.sidebar.title("🔎 筛选条件")
city_sel = st.sidebar.selectbox("城市", ["全部"] + sorted(df_all["city"].unique().tolist()))
district_sel = st.sidebar.selectbox("区域", ["全部"] + sorted(df_all["district"].unique().tolist()))
rmin, rmax = int(df_all["monthly_rent"].min()), int(df_all["monthly_rent"].max())
price = st.sidebar.slider("月租区间（元/月）", rmin, rmax, (rmin, rmax), step=100)

mask = pd.Series(True, index=df_all.index)
if city_sel != "全部":
    mask &= df_all["city"] == city_sel
if district_sel != "全部":
    mask &= df_all["district"] == district_sel
mask &= df_all["monthly_rent"].between(price[0], price[1])
df = df_all[mask].reset_index(drop=True)
st.sidebar.markdown(f"筛选后房源：**{len(df):,}** / {len(df_all):,} 套")
st.sidebar.caption("实验6 · 链家大数据加载与 KNN 推荐\n\n曾梓浩 · 424470122")

st.title("🏠 链家租房数据分析平台")
st.caption("Python 数据分析与可视化 · 实验6 · 链家大数据加载与 KNN 推荐")

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["📊 首页概览", "🏙️ 城市分布", "🎯 KNN 推荐", "🔍 全文检索", "⚡ 性能对比"])

# ---------------------------------------------------------------- Tab1 首页概览
with tab1:
    st.subheader("核心指标")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("房源总数", f"{len(df):,}")
    c2.metric("城市数", f"{df['city'].nunique()}")
    c3.metric("平均月租（元）", f"{df['monthly_rent'].mean():,.0f}" if len(df) else "—")
    c4.metric("中位面积（㎡）", f"{df['area'].median():.1f}" if len(df) else "—")

    st.subheader("数据字典（outputs/data_dictionary.csv）")
    dd = read_out("data_dictionary.csv")
    if dd is not None:
        st.dataframe(dd, use_container_width=True, hide_index=True)
    else:
        st.info("未找到 outputs/data_dictionary.csv")

    st.subheader("房源明细（前 20 行）")
    st.dataframe(df.head(20), use_container_width=True, hide_index=True)

# ---------------------------------------------------------------- Tab2 城市分布
with tab2:
    st.subheader("各城市房源量")
    st.bar_chart(df["city"].value_counts())

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("区域 TOP10（房源量）")
        st.bar_chart(df["district"].value_counts().head(10))
    with col_b:
        st.subheader("各城市平均月租（元）")
        st.bar_chart(df.groupby("city")["monthly_rent"].mean().round(0).sort_values(ascending=False))

    st.subheader("分城市汇总")
    if len(df):
        summ = (df.groupby("city")
                  .agg(房源数=("id", "count"), 平均月租=("monthly_rent", "mean"),
                       平均面积=("area", "mean"), 平均单价=("unit_price", "mean"))
                  .round(1).sort_values("房源数", ascending=False).reset_index())
        st.dataframe(summ, use_container_width=True, hide_index=True)

# ---------------------------------------------------------------- Tab3 KNN 推荐
with tab3:
    st.subheader("KNN 相似房源推荐")
    st.caption("特征：area（面积）× monthly_rent（月租）→ StandardScaler 标准化 → 欧氏距离 Top-11（越靠前越相似）")
    d_knn, scaler, nn = build_index()

    col1, col2 = st.columns(2)
    area_q = col1.slider("面积（㎡）", int(np.floor(d_knn["area"].min())), int(np.ceil(d_knn["area"].max())), 60, 1)
    rent_q = col2.slider("月租预算（元/月）", int(d_knn["monthly_rent"].min()), int(d_knn["monthly_rent"].max()), 3100, 50)

    q = scaler.transform([[area_q, rent_q]])
    dist, idx = nn.kneighbors(q)
    res = d_knn.iloc[idx[0]].copy().reset_index(drop=True)
    res.insert(0, "排名", range(1, len(res) + 1))
    res["距离"] = np.round(dist[0], 4)
    st.dataframe(res[["排名", "id", "city", "community", "district", "bedrooms",
                      "area", "monthly_rent", "unit_price", "距离"]],
                 use_container_width=True, hide_index=True)

    with st.expander("对比：不标准化直接用原始量纲（月租会主导距离）"):
        raw_nn = NearestNeighbors(n_neighbors=6, metric="euclidean").fit(d_knn[["area", "monthly_rent"]].to_numpy(float))
        d_raw, i_raw = raw_nn.kneighbors([[area_q, rent_q]])
        raw = d_knn.iloc[i_raw[0]].copy()
        raw["距离"] = np.round(d_raw[0], 2)
        st.dataframe(raw[["id", "city", "community", "area", "monthly_rent", "距离"]],
                     use_container_width=True, hide_index=True)

    st.caption("k 值越大，后段邻居距离增长越快（k=20 时第 20 名距离约为第 5 名的 1.6 倍）。")

# ---------------------------------------------------------------- Tab4 全文检索
with tab4:
    st.subheader("SQLite FTS5 全文检索（listings_fts / listings_fts_tri）")
    if not (DB_PATH and os.path.exists(DB_PATH)):
        st.info("未找到 lianjia.db，请先在 L4_fts5.ipynb 中生成。")
    else:
        kw = st.text_input("关键词（小区名 / 区域）", value="万科城西区")
        mode = st.radio("分词器", ["unicode61（整词精确）", "trigram（三字子串）"], horizontal=True)
        table = "listings_fts" if mode.startswith("unicode61") else "listings_fts_tri"
        if kw.strip():
            try:
                n_hit, t_fts, hit_df = fts_search(table, kw.strip())
                n_like, t_like = like_search(kw.strip())
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("FTS5 命中", f"{n_hit:,}")
                m2.metric("FTS5 耗时（ms）", f"{t_fts:.3f}")
                m3.metric("LIKE 命中", f"{n_like:,}")
                m4.metric("LIKE 耗时（ms）", f"{t_like:.2f}")
                if n_hit == 0:
                    st.warning("当前分词器下无命中：unicode61 只能整词匹配中文，可换 trigram 试子串。")
                else:
                    st.dataframe(hit_df, use_container_width=True, hide_index=True)
            except sqlite3.OperationalError as e:
                st.error(f"查询语法错误：{e}")

# ---------------------------------------------------------------- Tab5 性能对比
with tab5:
    st.subheader("① 5 种加载策略对比（outputs/load_performance.csv）")
    lp = read_out("load_performance.csv")
    if lp is not None:
        st.dataframe(lp, use_container_width=True, hide_index=True)
        st.bar_chart(lp.set_index("策略")[["耗时_ms"]])
        st.bar_chart(lp.set_index("策略")[["内存_MB"]])
    png = os.path.join(FIG_DIR, "L1_load_compare.png")
    if os.path.exists(png):
        st.image(png, caption="figures/L1_load_compare.png")

    st.subheader("② dtype 压缩对比（outputs/dtype_compare.csv）")
    dc = read_out("dtype_compare.csv")
    if dc is not None:
        st.dataframe(dc, use_container_width=True, hide_index=True)

    st.subheader("③ FTS5 vs LIKE（outputs/fts5_vs_like.csv）")
    fl = read_out("fts5_vs_like.csv")
    if fl is not None:
        st.dataframe(fl, use_container_width=True, hide_index=True)

    st.subheader("④ 分块读取性能（outputs/chunk_performance.csv）")
    cp = read_out("chunk_performance.csv")
    if cp is not None:
        st.dataframe(cp, use_container_width=True, hide_index=True)