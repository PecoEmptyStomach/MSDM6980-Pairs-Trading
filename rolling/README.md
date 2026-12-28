# 美股配对筛选复现说明

[三页报告](../reports/美股配对筛选研究.pdf) · [报告源稿](../reports/美股配对筛选研究.md) · [48 组主结果](../results/final/matched.csv) · [逐对结果及公司名](../results/final/pairs.csv.gz)

## 从现有排名复现

在 MSDM6980 根目录运行。先按根目录 README 重建 results/rolling，再使用本地缓存，无需解压或联网。

```sh
mkdir -p tmp
export TMPDIR="$PWD/tmp" MPLCONFIGDIR="$PWD/tmp/mpl"
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
PY=python
"$PY" -B rolling/convergence.py
"$PY" -B rolling/check_final.py
"$PY" -B rolling/sensitivity.py
"$PY" -B rolling/final_charts.py
"$PY" -B rolling/render_study.py
```

本机为 Python 3.14.8、NumPy 2.5.3、SciPy 1.17.0、pandas 3.0.6、Polars 1.44.2、statsmodels 0.15.0、Matplotlib 3.11.2。排版使用 macOS 的 Hiragino Sans GB 和 STHeiti。图表从结果自动生成，PDF 读取定稿的 Markdown 和两张图。更换数据或参数后要同步核对正文与表格。

如需从更早阶段重建，沿用上述环境配置，以同样的 Python 和 -B 参数运行以下文件。

1. 缺少日线时运行 prepare.py，再用 audit_daily.py 检查日线。原始 ZIP 保留在 Data，分钟审计和日线审计在 reports。研究只读日线，不运行压缩包内的代码。
2. 初始单期结果由 select_pairs.py 生成，verify_results.py 核对，输出在 results 根目录。这一轮只有形成期，未评估未来表现。
3. 重建滚动股票池和排名时先运行 rolling/rank.py，然后执行上面五步。使用[本地历史行业标签](../Data/industry/README.md)，仅刷新原始行业版本才需要 snapshots.py。缓存位于 `results/rolling/`，包括 schedule.csv、universe.csv、prices.csv、adf.csv 和 ranks 下的 92 个 Parquet。

## 如何读取结果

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
