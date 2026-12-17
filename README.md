# 链家大数据加载与 KNN 推荐 · 实验6

> Python 数据分析与可视化 · 实验6（T1–T5）· 个人独立完成：曾梓浩 424470122

基于链家租房样本数据（`lianjia_sample.csv`，20000 行 × 12 列，11 个城市）完成：
5 种大数据加载策略对比、dtype 内存压缩、chunked 分块读取、log1p 偏态处理 + SQLite FTS5 全文检索、
KNN 相似房源推荐，以及一个 Streamlit 5 Tab 租房数据分析平台。

## 目录结构

```
.
├── app.py                  # Streamlit 5 Tab 平台（首页概览 / 城市分布 / KNN 推荐 / 全文检索 / 性能对比）
├── requirements.txt        # Streamlit Cloud 部署依赖
├── lianjia.db              # SQLite：listings + listings_fts(unicode61) + listings_fts_tri(trigram)
├── AI_LOG.md               # AI 协作记录（6 条，五要素齐全）
├── ipynb/
│   ├── L1_load.ipynb       # 租房数据加载与数据字典
│   ├── L2_dtype.ipynb      # dtype 内存压缩 + 一致性验证
│   ├── L3_chunked.ipynb    # chunked 分块读取 + 加权/增量聚合
│   ├── L4_fts5.ipynb       # log1p + SQLite FTS5 全文检索
│   ├── L5_knn_app.ipynb    # KNN 推荐 + Streamlit 平台
│   └── lianjia_sample.csv  # 数据（20000 × 12）
├── figures/                # 13 张图（L1–L5 图表 + 5 张平台截图）
└── outputs/                # 对比表、数据字典、一致性说明等
```

## 运行方式

```bash
pip install -r requirements.txt
streamlit run app.py
```

Notebook 按 L1 → L5 顺序执行即可（工作目录为 `ipynb/`，相对路径读 `lianjia_sample.csv`，写 `../figures`、`../outputs`、`../lianjia.db`）。

## 关键实测结果

| 项目 | 结果 |
| --- | --- |
| 数据规模 | 20000 行 × 12 列，1.910 MB，11 个城市（上海 1864 最多，苏州 1742 最少） |
| 加载策略（中位数） | 全量 read_csv 32.16 ms / 9.102 MB；usecols 24.94 ms / 4.896 MB；usecols+dtype 27.70 ms / 0.388 MB；chunksize=2000 68.48 ms；read_parquet 11.63 ms（0.413 MB） |
| dtype 压缩 | 9.102 MB → 1.610 MB（**−82.3%**）；floor 收益最大 −98.7%；id→category 反而 1.145 → 1.687 MB（1.47×） |
| 聚合一致性 | sum 最大相对误差 6.18e-11；category 频数/类别/缺失完全一致 |
| 分块聚合（chunk_size=3000） | 加权均值 3755.907（差 0）vs 简单平均 3756.100（差 0.193）；Chan 增量标准差 2406.0760（差 1.0e-11） |
| log1p | monthly_rent 偏度 1.9652 → 0.0238；expm1 还原最大误差 1.455e-11 |
| FTS5 vs LIKE（「万科城西区」） | 20k：0.053 ms vs 5.081 ms（**95.7×**）；1M：1.084 ms vs 176.57 ms（**162.9×**） |
| 中文分词 | unicode61：「万科城西区」527 条、「万科」0 条；trigram：「万科城」2560 条、「地铁」0 条 |
| 批量插入 1 万行 | 逐条 34.0 ms；executemany 25.8 ms；autocommit 1000 行 11478 ms |
| KNN（重庆 华润悦府西区 59.7㎡ / 3100 元） | Top-5：面积 59.5–60.3 ㎡、月租 3090–3130 元、距离 0.0054–0.0207；不标准化时月租全 3100、面积 56.1–63.2 ㎡；k=20 第 20 名距离 0.0338（1.6× / 6.3×） |

## 在线体验（Streamlit Cloud）

🔗 **在线地址：https://lianjia-knn-dashboard-zzh.streamlit.app/**

打开即可使用 5 个 Tab 平台（首页概览 / 城市分布 / KNN 推荐 / 全文检索 / 性能对比）。免费实例长时间无人访问会自动休眠，首次打开需等待数十秒唤醒。

- 仓库地址：https://github.com/ZsilenceZ-ZZH/lianjia-knn-dashboard
- Streamlit Cloud 部署入口（GitHub URL 填到 `app.py`）：https://github.com/ZsilenceZ-ZZH/lianjia-knn-dashboard/blob/main/app.py