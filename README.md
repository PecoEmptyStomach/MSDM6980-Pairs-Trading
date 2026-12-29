# MSDM6980 · 美股配对筛选

[两版实验对比](reports/新旧版实验对比.md) · [扩展版报告](reports/美股配对筛选研究_日成交额500万美元.pdf) · [标普版报告](reports/美股配对筛选研究.pdf)

## 扩展版 · 近半年日成交额中位数至少 500 万美元

在相同的 26 个历史季度，每季取前 20 对，距离法的三个月未收敛率为 48.6%，协整法为 59.7%。建议先看距离法前 20 对，扩展至前 100 对。2026-12-21 截止的六个月形成期内，2,772 只股票中有 98 对通过正式协整检验，其中 87 对含 PAYO。

[图文版](reports/美股配对筛选研究_日成交额500万美元.md) · [逐期筛选统计](results/turnover5m/schedule.csv) · [四档规模对照](results/turnover5m/quality.csv) · [核验记录](results/turnover5m/verification.json)

## 标普版 · 标普 500 成分股中流动性最高的 200 只合格股票

[图文版](reports/美股配对筛选研究.md) · [主表](results/final/matched.csv) · [指标说明](rolling/README.md)

六个月形成期、全池配对。按 26 个历史季度的三个月表现，建议将协整统计量前 200 对、距离前 100 对合并研究。最新一期截止 2026-12-21，去重后有 298 对，其中仅 ADP–CME 符合正式协整标准。该期没有样本外行情，历史结果也没有检验交易收益。

[最新名单](results/pools/latest_candidates.csv) · [历史逐季名单](results/pools/history_candidates.csv) · [最新完整排名](results/pools/latest_ranking.csv) · [正式通过名单](results/pools/confirmed.csv) · [四档规模对照](results/pools/quality.csv)

历史完整排名 history_ranking.parquet 按仓库规则仅保存在本地 results/pools，重建方式见下文。历史名单仅含当时可见数据，具体字段与使用限制见[复现说明](rolling/README.md)。

## 独立 Python 环境

请使用 Python 3.14（原实验为 3.14.8）。固定版本的 NumPy 要求 Python 3.12 或以上。依赖清单仅包含项目直接使用的八个库。NumPy、SciPy、pandas、Polars 和 statsmodels 用于数据处理和统计计算，Matplotlib、Pillow 和 fonttools 用于绘图与 PDF 排版。

在仓库根目录创建项目专用环境。macOS 和 Linux 使用以下命令。

~~~sh
python3.14 -m venv .venv
source .venv/bin/activate
~~~

Windows PowerShell 使用以下命令。

~~~powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
~~~

激活后安装依赖并检查版本兼容性。

~~~sh
python -m pip install -r requirements.txt
python -m pip check
~~~

可选的分钟审计需要系统提供 America/New_York 时区。缺少时区数据库的系统可运行 python -m pip install tzdata。

## 快速复核

在已激活的环境中运行以下命令。

~~~sh
python -B rolling/check_pools.py --published-only
python -B verify_summary.py
~~~

第一条命令核对 7,551 条历史候选、298 条最新候选、最新完整排名和 24 组规模指标，并与先前前 20 名的结果交叉核对。[候选池核验记录](results/pools/verification.json)

第二条命令从 [逐对记录](results/final/pairs.csv.gz) 筛选 matched=True 且 sample=rank 的记录，重算 48 组主表并逐列比对。此步骤无需行情。完整核验见 [verification.json](results/final/verification.json)。

## 从原始数据重建

通过团队授权渠道取得 Alpaca SIP 数据包，放在 Data/alpaca-pairs-funnel.zip（约 13 GB）。包内根目录为 alpaca-pairs-funnel/，含 stage1_daily 日线 Parquet 与 universe 交易日历及股票资料。日线覆盖 2019-12-23 至 2026-12-21。行业快照随仓库提供。[来源与许可](Data/industry/README.md)

### 标普版

按下列顺序执行。select_pairs 会提取日线和股票资料，生成 results 根目录的单期实验。audit_daily 输出日线审计。可选的 prepare.py 还会审计分钟数据。

~~~sh
python -B select_pairs.py
python -B audit_daily.py
python -B verify_results.py
python -B rolling/rank.py
python -B rolling/convergence.py
python -B rolling/check_final.py
python -B rolling/sensitivity.py
python -B rolling/pool_size.py
python -B rolling/check_pools.py
python -B rolling/final_charts.py
python -B rolling/render_study.py
~~~

rolling/rank.py 生成本地价格和排名缓存。后续脚本依次计算收敛结果、独立核验和比较、敏感性分析、绘图与排版。脚本会覆盖同名输出，调整参数后需同步修订 reports 中的报告源稿和表格。

### 扩展版

先完成上面的标普版重建，供跨样本核验使用。排名步骤需安装 clang。扩展版的逐对名单与行情缓存由以下命令在本地生成，汇总结果见 [results/turnover5m](results/turnover5m)。

~~~sh
python -B screen_broad.py
python -B -m rolling.broad_rank
python -B -m rolling.broad_select
python -B -m rolling.broad_evaluate
python -B -m rolling.broad_sensitivity
python -B -m rolling.broad_check
python -B -m rolling.broad_charts
python -B rolling/render_study.py --broad
~~~

绘图自动查找中文字体，也可提供 fonts/chart.ttf。PDF 原版排版使用 macOS 黑体，其他系统请提供 fonts/Light.ttf 和 fonts/Medium.ttf 两款中文字体。字体会影响换行与分页。

## 团队协作

阅读 [AGENTS.md](AGENTS.md) 后从 main 创建工作分支，提交前用 git diff --cached --stat 检查文件范围，通过 Pull Request 说明参数变化和核验结果。原始数据、价格矩阵、滚动缓存、环境、字体及凭据仅在本地使用。
