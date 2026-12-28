# 美股配对筛选复现说明

[三页报告](../reports/美股配对筛选研究.pdf) · [报告源稿](../reports/美股配对筛选研究.md) · [48 组主结果](../results/final/matched.csv) · [逐对结果及公司名](../results/final/pairs.csv.gz)

## 从现有排名复现

在 MSDM6980 根目录运行。先按根目录 README 重建 results/rolling，再使用本地缓存，无需解压或联网。

```sh
mkdir -p tmp
export TMPDIR="$PWD/tmp" MPLCONFIGDIR="$PWD/tmp/mpl"
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
PY=python  # 本机使用父目录环境时，改为 PY="$(dirname "$PWD")/.venv/bin/python"
"$PY" -B rolling/convergence.py
"$PY" -B rolling/check_final.py
"$PY" -B rolling/sensitivity.py
"$PY" -B rolling/pool_size.py
"$PY" -B rolling/check_pools.py
"$PY" -B rolling/final_charts.py
"$PY" -B rolling/render_study.py
```

本机为 Python 3.14.8、NumPy 2.5.3、SciPy 1.17.0、pandas 3.0.6、Polars 1.44.2、statsmodels 0.15.0、Matplotlib 3.11.2。排版使用 macOS 的 Hiragino Sans GB 和 STHeiti。图表从结果自动生成，PDF 读取定稿的 Markdown 和一张图。更换数据或参数后要同步核对正文与表格。

如需从更早阶段重建，沿用上述环境配置，以同样的 Python 和 -B 参数运行以下文件。

1. 缺少日线时运行 prepare.py，再用 audit_daily.py 检查日线。原始 ZIP 保留在 Data，分钟审计和日线审计在 reports。研究只读日线，不运行压缩包内的代码。
2. 初始单期结果由 select_pairs.py 生成，verify_results.py 核对，输出在 results 根目录。这一轮只有形成期，未评估未来表现。
3. 重建滚动股票池和排名时先运行 rolling/rank.py，然后执行上面五步。使用[本地历史行业标签](../Data/industry/README.md)，仅刷新原始行业版本才需要 snapshots.py。缓存位于 `results/rolling/`，包括 schedule.csv、universe.csv、prices.csv、adf.csv 和 ranks 下的 92 个 Parquet。

## 六个月全池排名和候选池

已保留日线、results/rolling 缓存和上一轮结果时，只需执行上面的 pool_size.py 和 check_pools.py。前者核对历史股票池、复用 26 期排名，并用截止 2026-12-21 的日线生成单独一期。后者对照原 Top 20、独立复算每期两法第 1、20、50、100、200 名，核验名单、日期与四项指标。核验结果见 [verification.json](../results/pools/verification.json)。

[results/pools](../results/pools/) 下的文件分为三类。

- **完整排名**。latest_ranking.csv 每对一行，两榜各 19,900 对。history_ranking.parquet 包含此前 26 期共 517,400 行，按仓库约定留在本机。分别按 cutoff 分组，再按 eg_rank 或 ssd_rank 升序即可恢复完整榜单。截止日、形成期首末交易日和行业资料发布日期分别为 cutoff、first_session、last_session、snapshot。每期都核对当时可得的行业版本和流动性名单。最新行业快照为 2026-09-07。
- **供后续研究的名单**。latest_candidates.csv 和 history_candidates.csv 按季度去重。in_eg200 与 in_ssd100 标明入选渠道，可双选。两列公司的代码与名称为 y、company_y 和 x、company_x。价差为 log(y 价格) − alpha − beta × log(x 价格)，中心与样本标准差为 train_mean 和 train_sd。两种方法共用相同口径。价格反映当日收盘后信息，后续研究须从 cutoff 之后开始。历史名单只使用当时数据，不以未来存续或验证表现替换入选股。规模是在本样本比较后确定的，评估新策略时应另留未参与选择的时间段。
- **正式协整结果**。p 为原始 EG 检验 p 值，holm_all 在每个截止日的全部 19,900 对内校正。i1 要求两股均符合单整诊断，confirmed 还要求 holm_all ≤ 0.05。confirmed.csv 跨全部日期保留正式通过记录，不受名次限制。筛选最新期时使用 cutoff。历史 37 条正式记录中 35 条进入 EG 前 200。另两条的名次为 226 和 229。不要把不同季度的重复入选视为独立发现。

[规模比较](../results/pools/quality.csv)按方法、期限和累计 Top N 汇总，marginal.csv 按不重叠的 1–20、21–50、51–100、101–200 名汇总。三个月主比较使用全部 26 季，共同 19 季另见 common19.csv。counts.csv 给出各期交集、并集、正式通过数、单股出现最多的次数。combined.csv 只在两榜去重后计数。quarterly.csv 按季汇总。contrasts.csv 记录较大档减较小档的差及 95% 区间，按连续四季循环区块配对重抽 10,000 次，种子 6980，未校正探索多个规模的影响。

outcomes.csv.gz 是历史两法各前 200 名的事后验证结果，切勿用作选股输入。按 cutoff、y、x 连接排名，按 method、horizon 区分样本。半年窗口彼此重叠，2026-09-21 截止的最后一季没有完整半年，2026-12-21 的新名单完全不进入评估。原 48 组实验仍在 results/final。

**公司行动提示**。最新协整前 200 对含 HON 的有 102 对。6 月 29 日 HON 收盘价由上一交易日的 464.42 变为 227.80，公司当日宣布完成航空业务分拆。[Honeywell 公告及 SEC 附件 99.1](https://www.sec.gov/Archives/edgar/data/773840/000077384026000084/exhibit991-pressrelease629.htm) 原始排名如实保留，未将分拆当成普通价格回归，也未追溯删股。可在合并名单中筛选 i1=True 优先核查 127 对，该筛选只供复核，报告规模对照表未采用此限制。

## 原滚动实验与通用指标

训练区间为 (T−L 个月, T]，验证区间为 (T, T+h 个月]。每三个月滚动，T 取季度末月的 21 日。按最后训练交易日前已发布的标普 500 快照识别公司和 GICS 细分行业。快照会滞后，未按新代码回填历史。所有可用形成长度共用当时最长窗口每日有价且有量的股票，按过去 6 个月日成交额中位数选前 200。同行业候选少，保留相同数量时入选比例更高。

每个窗口、范围、方法分别取前 20。SSD 按首日归一化价格的平方距离升序，EG 按含常数对数回归的残差检验统计量升序。固定代码字母序，允许负斜率，残差检验用 BIC 在 0–5 阶选阶。sample=rank 是主榜，i1 先要求两股的对数价格 ADF 不拒绝单位根且一阶差分拒绝，confirmed 还要求 EG 在该窗口和范围全体候选中通过 5% Holm 校正，不补足 20。三种名单有交集，请分别使用。

[结果目录](../results/final/)中的 pairs.csv.gz 每行对应一条名单记录和一个验证期。同一配对可以反复出现。主报告筛选 sample=rank 且 matched=True，以完整形成期的对数回归残差均值和样本标准差为基准，两法在验证期内均不重新估计。缺价整条标记 missing，不补价或替换。合并时先加总分子和分母。

| 核心指标 | 计算方式 |
|---|---|
| ncr | 首次观察到绝对偏离严格大于 2 个历史标准差即触发，包括验证首日。未触发为 no_trigger，触发后至少回归一次为 returned，从未回归为 unresolved。分母 triggered 为后两者之和。unresolved_all 改用全部有效记录作分母。 |
| avg_days | 从偏离到首次触及或穿过均值的交易日之差，回归次日起可重新计次。duration_sum 除以完成事件数 completed。期末仍偏离的事件单列 censored，pending_from 和 censored_days 保留日期与随访长度。同一配对可既有完成又有未完成事件。 |
| cross60 | 验证期内略过恰好为零的点，按相邻异号次数乘 60 再除以交易日数，最后取有效记录均值。只触及均值就折返可完成收敛，但不计穿越。 |
| adf_rate | 仅用验证期价差，ADF 含常数、固定 1 阶。统计量小于样本长度对应的 5% 临界值计为通过，分母为有效记录数。另存原始 p 值与按名单做 Holm 校正的 p 值，后者仅供敏感性分析。 |

## 表格索引与核验

- matched.csv 对齐 19 个共同截止日。by_method、by_scope、by_months 为分组汇总。available.csv 用足每种配置的历史，1、3、6 个月分别覆盖 92、92、88 个形成窗口。calendar 和 by_origin 给出日期和逐期结果。quarterly、years 覆盖三个月验证可用的 20 个共同季度，按验证结束年分组。
- confirmed.csv 按是否属于共同期分列非空显著名单，只有 matched=True 用于主比较。i1.csv 为诊断后重排。positive_beta.csv 仅保留主榜正斜率且不递补。fixed6 和 fixed6_by_months 将所有价差改用形成期末 6 个月估计，检查排名与价差估计长度的影响。
- first_month.csv 仅事后追踪首月已触发且有完整半年行情的固定样本。nonoverlap.csv 将半年验证按起点隔季拆分。comparisons.csv 按起点配对，连续 4 季循环区块抽样 10,000 次，种子 6980。区间仅供参考，未校正事后参数选择。
- [核验记录](../results/final/verification.json)覆盖 1,088 张榜单，逐榜独立复算 1,077 条有完整行情的榜首记录。训练阶段另对 1,271 个 EG 结果用 statsmodels.coint 复核。

## 文献与调整

- Krauss (2015)，文献全名见报告 第 2、3 节讨论距离、协整与穿越。每 60 日的折算是为统一观察长度。
- [Do & Faff (2010)，表 2](https://doi.org/10.2469/faj.v66.n4.1) 按全部配对区分未交易、发散、一次及多次完成。本文合并后两类，主比例以已偏离者为分母。用冻结的对数价差和实际观察日计时，未模拟交易执行滞后或总回报路径。
- [Huang & Martin (2019)，表 6](https://doi.org/10.1080/00036846.2018.1545080) 对亏损配对重新检验，其复检区间包含部分训练数据。本文对所有有效候选仅用验证期复检。短样本检验能力有限。
