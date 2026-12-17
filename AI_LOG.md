# AI_LOG · 实验6（链家大数据加载与 KNN 推荐）

- 使用工具：Trae（AI 编程助手）
- 每条记录包含五要素：**① 时间/环节** → **② 提示词** → **③ AI 输出** → **④ 人工核验** → **⑤ 采信/修改结果**

---

## 记录 1｜L1 加载策略对比脚本（2026-12-17 · L1_load.ipynb）

- **提示词**：你是 Python 数据分析助教。请为 `lianjia_sample.csv`（20000×12）写一段 pandas 基准测试代码：对比全量 read_csv、usecols 裁剪、usecols+dtype、chunksize=2000、read_parquet 五种策略；每种重复 7 次取中位数，内存用 memory_usage(deep=True)；最后输出 CSV。限制：只能读取本地文件，不要改数据。
- **AI 输出**：给出 `bench()` 计时函数与五个策略的读法，并建议先 `nrows=5` 看结构；但第一版把 Parquet 写到了 `outputs/` 后又在同一段里量内存，导致全量 read_csv 的 deep 内存从 9.102 MB 变成 10.186 MB（to_parquet 改变了 object 列的字符串对象，sys.getsizeof 变大）。
- **人工核验**：跑完后对照 `outputs/load_performance.csv` 发现全量内存 10.186 MB 与步骤 1 打印的 9.102 MB 对不上，逐列对比后定位到 `to_parquet` 之后再量内存的问题。
- **采信/修改**：采纳代码框架；把每个策略的内存测量提前到各自的 bench 之后立即进行（先测内存再 to_parquet），重跑后全量 9.102 MB，与步骤 1 一致。

## 记录 2｜dtype 压缩与一致性验证（2026-12-17 · L2_dtype.ipynb）

- **提示词**：请按指导书 L2 的要求写 dtype 压缩：bedrooms/year_built 用 to_numeric downcast 整数，area/monthly_rent/unit_price/subway_distance 转 float32，低基数字符串转 category；输出优化前后逐列内存对比；再做「优化前后 sum/min/max 相对误差」与「category 前后频数一致」两张一致性表；另外验证 id 列转 category 是否会更省内存。
- **AI 输出**：给出了优化函数与对比表代码；建议把所有 object 列都转 category（包括 id）。
- **人工核验**：按建议试了 id→category，实测 1.145 MB → 1.687 MB（1.47 倍），反而变大；查 `df['id'].nunique()=19999/20000` 确认是高基数列。另发现先 `astype('category')` 再量 df 的 deep 内存会失真，需在转换前先存一份逐列内存。
- **采信/修改**：去掉「id 也转 category」的建议，改为对照实验写进 Notebook；把 m_before 提前到读入后立即计算；最终 9.102 → 1.610 MB（−82.3%），sum 最大相对误差 6.18e-11，category 频数一致全 True。

## 记录 3｜分块加权均值与增量标准差（2026-12-17 · L3_chunked.ipynb）

- **提示词**：请写 chunked 分块读取示例：用 chunksize=3000 流式累加 Σsum、Σn 求加权均值，并与全表均值比较、与各块均值的简单平均比较；再用 Chan 并行方差公式逐块合并 (n, mean, M2) 增量合成全局标准差；再对比 chunk_size = 500/1000/2000/5000/10000/20000 的耗时与 tracemalloc 峰值内存。
- **AI 输出**：给出加权均值、Chan 合并公式与 tracemalloc 测峰的代码，思路正确；但第一版把加权均值和简单平均写在等长分块（2000 行×10 块）上，两个数完全相等（都是 3755.907），看不出差别。
- **人工核验**：检查 `block_means` 长度发现等长分块时简单平均恰好等于加权均值，换 `chunksize=3000`（6×3000+2000 不等长）后复算：加权 3755.907，简单平均 3756.100，差 0.193，与公式推导一致。
- **采信/修改**：采纳 Chan 公式与 tracemalloc 方案；把演示用的 chunk_size 改为 3000 并写明「块大小不等时简单平均有偏」；增量标准差 2406.0760 与一次性 2406.0760 差 1.0e-11。

## 记录 4｜SQLite FTS5 与中文分词（2026-12-17 · L4_fts5.ipynb）

- **提示词**：请写 SQLite FTS5 全文检索示例：把 df 写入 lianjia.db 的 listings 表；建 listings_fts（默认 unicode61）与 listings_fts_tri（tokenize='trigram'）两个 FTS5 表；对关键词做 FTS5 MATCH 与 LIKE '%kw%' 的耗时对比（2 万行 + 复制到 100 万行）；再测试 unicode61/trigram 对「万科城西区」「万科」「万科城」「地铁」的召回；最后对比逐条 execute、executemany、autocommit 三种插入方式的耗时。
- **AI 输出**：代码能跑通，并提示「中文需要分词器」；但第一版 autocommit 测试用的是 `:memory:` 数据库，测出来 1000 行只要 22 ms，与真实磁盘写入的差距完全没体现。
- **人工核验**：想明白内存库没有 fsync，不能代表真实事务开销；把 autocommit 测试换成磁盘临时库，1000 行耗时 11478 ms，与 executemany（1 万行 25.8 ms）差距合理。另实测 unicode61 查「万科」为 0、trigram 查「万科城」2560 条，确认「unicode61 不是中文分词器」。
- **采信/修改**：采纳 FTS5 对比框架；autocommit 改用磁盘库并写入报告；最终 2 万行 0.053 vs 5.081 ms（95.7×），100 万行 1.084 vs 176.57 ms（162.9×）。

## 记录 5｜KNN 推荐与 Streamlit 5 Tab 平台（2026-12-17 · L5_knn_app.ipynb、app.py）

- **提示词**：请用 sklearn 的 StandardScaler + NearestNeighbors 写 KNN 相似房源推荐：特征 area 与 monthly_rent，对目标房源（重庆 华润悦府西区 59.7㎡ / 3100 元）取 Top-5 并剔除自身；再对比不标准化的推荐结果；把 k 改成 20 看第 20 名距离。另写一个单文件 Streamlit app.py，用 st.tabs 做 5 个 Tab（首页概览 / 城市分布 / KNN 推荐 / 全文检索 / 性能对比），侧边栏按城市、区域、月租筛选。
- **AI 输出**：KNN 代码正确给出 Top-5（距离 0.0054~0.0207）；Streamlit 第一版用 matplotlib 画中文图（Streamlit Cloud 的 Linux 环境没有微软雅黑，中文会变方框），且检索只做了 unicode61 一种模式。
- **人工核验**：本地启动 `streamlit run app.py` 逐页检查：发现 matplotlib 中文在云端会缺字体，改为原生 st.bar_chart / st.dataframe；自己对照 938 行的目标房源核对 Top-5 的面积/月租数值；验证检索 tab 切换 trigram 后「万科城」有结果。
- **采信/修改**：采纳 KNN 方案；app 全部改为原生图表 + 双分词器切换（unicode61 / trigram），并计算 FTS5 与 LIKE 耗时在页面上显示；推送 GitHub 后在 Streamlit Community Cloud 部署上线：https://lianjia-knn-dashboard-zzh.streamlit.app/ 。

## 记录 6｜报告排版与数字核对（2026-12-17 · 实验报告 docx）

- **提示词**：请按学校「附件4-6 实验报告模板」的结构填写实验6报告（个人独立完成口径），把 L1–L5 的实测数字写进「二、实验总结与评价」，附录放表 A-1~A-5 与图 A-1~A-12，并统一三线表、字号和行距。
- **AI 输出**：生成了报告正文与附录表格；初稿里有几处数字是从记忆里填的（沿用旧机器的测值），与本机 outputs/*.csv 不一致（例如 FTS5 加速比写成了 47×）。
- **人工核验**：逐表逐图对照 outputs/ 的 CSV（load_performance、dtype_compare、chunk_performance、fts5_vs_like、knn_top5）重新核对：本机 FTS5 2 万行为 0.053 vs 5.081 ms（95.7×），100 万行 162.9×；把报告里所有数字改为与 CSV 一致，并在表下注明数据来源文件名。
- **采信/修改**：采纳模板结构与图表清单；删除所有与本次实测不符的旧数字，统一为本次运行输出，最终报告数字与 outputs/*.csv 逐一可查。