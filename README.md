# MSDM6980 · 美股配对筛选

[三页报告](reports/美股配对筛选研究.pdf) · [图文版](reports/美股配对筛选研究.md) · [主表](results/final/matched.csv) · [指标说明](rolling/README.md)

已完成单期筛选、92 个形成窗口的滚动排名、样本外收敛验证和敏感性分析。对齐 19 个截止日后，三个月验证期内，协整排名法与距离法的未收敛率分别为 63.5% 和 71.1%。下一步拟用新留出期复核全池六个月协整排名与同条件距离法。盈利能力尚待检验。

## 快速复核

从仓库根目录运行。原实验使用 Python 3.14.8，依赖版本见 [requirements.txt](requirements.txt)。

~~~sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -B verify_summary.py
~~~

Windows PowerShell 用 .venv/Scripts/Activate.ps1 激活环境。脚本从 [逐对记录](results/final/pairs.csv.gz) 筛选 matched=True 且 sample=rank 的记录，重算 48 组主表并逐列比对。此步骤无需行情。完整核验见 [verification.json](results/final/verification.json)。

## 从原始数据重建

通过团队授权渠道取得 Alpaca SIP 数据包，放在 Data/alpaca-pairs-funnel.zip（约 13 GB）。包内根目录为 alpaca-pairs-funnel/，含 stage1_daily 日线 Parquet 与 universe 交易日历及股票资料。日线覆盖 2019-12-23 至 2026-12-21。行业快照随仓库提供。[来源与许可](Data/industry/README.md)

按下列顺序执行。select_pairs 会提取日线和股票资料，生成 results 根目录的单期实验。audit_daily 输出日线审计。可选的 prepare.py 还会审计分钟数据。

~~~sh
python -B select_pairs.py
python -B audit_daily.py
python -B verify_results.py
python -B rolling/rank.py
python -B rolling/convergence.py
python -B rolling/check_final.py
python -B rolling/sensitivity.py
python -B rolling/final_charts.py
python -B rolling/render_study.py
~~~

rolling/rank.py 生成本地价格和排名缓存。后续脚本依次计算收敛结果、独立核验和比较、敏感性分析、绘图与排版。脚本会覆盖同名输出，调整参数后需同步修订 reports 中的报告源稿和表格。

绘图自动查找中文字体，也可提供 fonts/chart.ttf。PDF 原版排版使用 macOS 黑体，其他系统请提供 fonts/Light.ttf 和 fonts/Medium.ttf 两款中文字体。字体会影响换行与分页。

## 团队协作

阅读 [AGENTS.md](AGENTS.md) 后从 main 创建工作分支，提交前用 git diff --cached --stat 检查文件范围，通过 Pull Request 说明参数变化和核验结果。原始数据、价格矩阵、滚动缓存、环境、字体及凭据仅在本地使用。
