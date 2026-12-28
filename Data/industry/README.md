# 历史行业标签

historical_labels.csv 来自 [Farrell J. Aultman 的 sp500 仓库](https://github.com/fja05680/sp500) 在 2020-04 至 2026-09 间保存的 sp500.csv 历史版本。原表整理自 [Wikipedia 的标普 500 公司名单](https://en.wikipedia.org/wiki/List_of_S%26P_500_companies)。保留仓库 [MIT 声明](LICENSE.txt)。本文档中的整理版标签按 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) 共享，使用者应保留来源和变更说明。

每行的 published 为提交者记录的提交时刻转纽约日期，revision 是完整 Git 版本号。原表链接格式为 https://github.com/fja05680/sp500/blob/版本号/sp500.csv 。仅保留代码、名称、行业、子行业和 CIK，统一表头与代码中的点号，去除多余空白。没有把今天的行业覆盖写到旧版。提交时间是公开可用时间的近似，快照不保证实时反映变更，也不构成官方指数成员历史。

本地已有整理数据，无需联网重跑。若需刷新原始版本，可从 MSDM6980 下运行以下命令。第二行仅在已删除本地历史库的情况下执行。

```sh
mkdir -p tmp
git clone --bare --single-branch --no-tags https://github.com/fja05680/sp500.git tmp/sp-industry.git
python -B rolling/snapshots.py
```
