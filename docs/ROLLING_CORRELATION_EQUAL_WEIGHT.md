# 滚动相关性筛选与等权组合

独立入口：`scripts/step6_rolling_corr_equal_weight_signals.py`。相关性后端现为 pandas 每日完整矩阵批量计算。本脚本读取已有原始因子值和每日五日 IC 缓存，生成掘金所需的股票交易信号；不调用掘金，也不重新计算原始因子。

## 固定实验口径

| 参数 | 默认值 |
| --- | --- |
| 候选因子 | 189 个原始因子，排除 alpha30、alpha138 |
| 股票范围 | 当前剔除北交所的数据版本，仅沪深股票 |
| 因子筛选及方向更新 | 每 60 个交易日，从请求区间的首个信号日开始计数 |
| 股票评分及换仓 | 每 5 个交易日 |
| 相关性窗口 | 筛选日 T 之前完整 1250 个交易日，`[T-1250,T)` |
| 相关性 | 每日截面 Spearman 先取绝对值，再在窗口内对有效日求均值 |
| 筛选阈值 | 与每个已选因子的均值都严格小于 0.7；等于阈值也剔除 |
| 每日相关性的最低股票数 | 20 只共同有效股票 |
| 最低有效相关性天数 | 1000 日；不足记为不可判断，不当作低相关 |
| IC 排序 | 同一日历窗口内已成熟五日 IC 的有符号均值，再取绝对值降序 |
| 最低成熟 IC 天数 | 1000 日；不足或均值为零时无法确定方向，记录排除原因 |
| 入选因子数量 | 默认不固定，遍历完全部候选；传 `--n-factors 5` 时只保留相关性筛选后的前 5 个因子 |
| 组合 | 当前截面原始因子 zscore，按历史 IC 方向等权，权重绝对值为 `1/K` |
| 股票选择 | 综合得分前 400 只，股票等权；默认没有额外候补 |
| 默认区间 | 2021 年首个交易日至 2026-08-31 内的完整持仓周期 |

筛选依次保留 IC 较强者。若候选与任何一个已选因子的相关性均值达到阈值，就跳过该候选。IC 并列按因子名称排序。该顺延结果保证入选因子两两符合阈值，但不保证因子数量在所有可能组合中最多。

相关性每天都计算，采样步长为 1。每天将“股票×189因子”的数值交给 `DataFrame.corr(method="spearman", min_periods=20, numeric_only=True)`，一次生成完整矩阵。不会将日期和股票合并成一个截面，也不会每隔 5 日抽样或只选 5 个因子。

## 样本、缺失与时间

历史相关性每天使用当日 `quote_valid & ipo_eligible` 股票，保留原始因子正负，先把正负无穷值转换为 NaN，再用 pandas 对每一对因子的共同有限样本计算 Spearman，并列值用平均秩。常数截面、少于 20 只股票的截面保留为无效相关性。直接 `corr(method="spearman")` 会处理配对样本；不能替换成先对每列全局 `rank()` 再做 Pearson 相关性。

每日矩阵和缓存保存的是**带符号的相关系数**，没有对原始因子值取绝对值。滚动窗口的聚合才使用每日相关系数的绝对值，仍为 `mean(abs(rho)) < 0.7`，不改为 `abs(mean(rho))`。

滚动加减采用补偿求和，减少累计浮点误差；阈值判定仍严格使用 `< 0.7`，不增加宽容范围。

IC 的收益标签沿用原始缓存中的五日端点。筛选在 T 日收盘后进行，只使用满足 `IC信号日索引+5 <= T索引` 的标签。例如，T−5 日信号对应的退出收盘价在 T 日收盘已经可知，可以使用；更晚的标签不使用。相关性本身不需要收益标签，因此它的 1250 日窗口不再额外剔除最后 5 日。

股票评分的基础样本与当前全因子等权流程对齐：当日报价、IPO、交易 flags、行业及三个风格代理的可用性。行业及风格只在这里用于样本可用性检查，不对本实验的因子值做中性化。增加财务风格等其他样本条件不属于本次实验。

每只股票至少有 50% 的所选因子值有效，才进入评分样本。每个因子在该样本的有效值上做截面 zscore；缺失或常数项贡献零，固定除以当前入选因子数 K，不根据每只股票的有效因子数重新分配因子权重。若当期所有因子均无法评分或有效股票不足，不跳过周期或降低门槛，会停止并给出原因。

因子集合和方向在两个筛选日之间保持不变；股票每 5 日使用最新截面值重新评分。得分并列按股票代码排序。信号包遵守 T+1 早盘买入委托、T+5 14:55 清仓委托、T+6 观察日的接口，实际成交由掘金引擎决定。

## 运行命令

在项目根目录、已准备好原始缓存的环境中运行：

```powershell
python scripts/step6_rolling_corr_equal_weight_signals.py
```

默认输出目录：

```text
output/goldminer_multifactor/signals_rolling_corr1250_rotate60_abs0p7_top400_pandas
```

基于已经完成的源信号，只保留每个因子筛选日按历史成熟 IC 排序后的前 5 个入选因子，并重算股票组合：

```powershell
python scripts/step6_top5_from_rolling_corr_selection.py --n-factors 5
```

默认输出目录：

```text
output/goldminer_multifactor/signals_rolling_corr1250_rotate60_abs0p7_top5f_top400_pandas
```

该后处理脚本不会重算 1250 日相关性矩阵，而是读取源信号的 `factor_selection.csv`、`schedules.csv` 和原始因子缓存，按每个因子旋转日的前 5 个因子等权（权重 `1/5`）重新计算每个 5 日调仓期的股票得分和 top400。因子筛选仍按源信号的 60 日轮动；不是每 5 日重新选因子。

如果需要从原始因子重新走完整相关性筛选并同时截断因子数，也可以使用：

```powershell
python scripts/step6_rolling_corr_equal_weight_signals.py --n-factors 5
```

这条路径会重新校验/计算相关性缓存，速度明显更慢；有源信号时优先使用上面的后处理脚本。

工作目录默认采用本机系统临时目录下的 `gtja191_work`，也可通过 `GTJA_WORK_DIR` 或参数指定：

```powershell
python scripts/step6_rolling_corr_equal_weight_signals.py --work-dir D:/gtja191_work
```

原始因子采用逐因子无损 `.npy` 工作文件和内存映射，避免将所有因子面板同时载入内存。当前 3079×5464×189 的完整工作数据约需 **25.44 GB** 本机空间；每个因子文件约 135 MB。首次可能需要较长的解压和逐日排序时间，后续复用缓存。

相关性缓存默认保存到项目内 `data/processed/factor_corr_daily/<新指纹>/`。每天保存矩阵上三角的带符号相关系数和共同股票数，采用原子提交及 SHA256 校验；同一天不会因比较不同因子对而重复调用 `corr()`。窗口滚动时补算新日期，并复用已有的每日矩阵及滚动统计。使用 `--corr-cache-dir` 可另设位置。

默认一次读取 16 个交易日，当前股票和因子数量下，原始日期块约为 132 MB，另有 pandas 排名、相关性和缓存开销。可用下列参数降低内存占用：

```powershell
python scripts/step6_rolling_corr_equal_weight_signals.py --corr-batch-days 4
```

日期块大小只控制读取和内存，不改变统计口径或缓存身份，可以在 `--resume` 时调整。第一次计算1250日仍需要逐日生成1250个矩阵；一次函数调用生成的是某一天全部因子对，不是把五年数据合并计算一次。

批量后端使用新的缓存身份，不混用旧版按因子对保存的相关性缓存；已解压的原始因子工作文件可以继续复用。新默认输出名增加 `_pandas`，保留旧版信号。若显式指定旧实验的输出目录，会因代码/后端身份不同而拒绝续写，请改用新目录。

先跑少量完整信号周期可使用下面的命令；它仍然要为首次筛选计算完整历史窗口，不是廉价的帮助命令：

```powershell
python scripts/step6_rolling_corr_equal_weight_signals.py --max-periods 2 --output-dir output/goldminer_multifactor/signals_rolling_corr_smoke
```

仅查看参数、不读取数据和启动计算：

```powershell
python scripts/step6_rolling_corr_equal_weight_signals.py --help
```

## 续算与结果保护

```powershell
python scripts/step6_rolling_corr_equal_weight_signals.py --resume
```

相同参数、输入和代码版本下，复用原始工作数据及逐日相关性缓存，信号表重新组装；全部成功后才将 `.pending` 目录发布为正式输出。完整输出使用 `--resume` 时会先校验文件哈希，再复用。

已存在输出不会被覆盖。更改窗口、门槛、起止日期、股票数量或其他实验参数时，请使用不同的 `--output-dir`；参数或原始数据版本不一致不能接着写入同一份未完成输出。缓存损坏会报错，不自动用缺失值替代。各工作目录使用单写者锁，避免并发写同一份缓存。

输出和相关性缓存随项目根目录定位，改变 U 盘盘符后不需要修改脚本；系统临时工作缓存属于当前电脑，可在另一台电脑重新建立。不同实验可以复用身份一致的相关性缓存。

## 输出和回测

- `factor_rotations.csv`：每次筛选的窗口起止、最后成熟 IC 日期、候选和入选数量。
- `factor_selection.csv`：入选因子、顺序、IC 均值、有效 IC 天数、方向和组合系数；源信号保留全部幸存因子，top5 后处理只输出每个旋转日的前 5 个。
- `factor_rejections.csv`：IC 无效或相关性未通过的因子，及阻挡它的已选因子。
- `correlation_checks.csv`：顺延实际检查过的因子对、平均绝对相关性及有效天数。
- `sample_diagnostics.csv`、`factor_diagnostics.csv`：每次股票评分的样本数量、覆盖率相关统计和常数/无效因子状态。
- `targets.csv`、`schedules.csv`、`calendar.csv`、`entry_flags.csv`、`exit_flags.csv`：掘金信号包。
- `manifest.json`：输入、代码、参数、缓存指纹和输出文件 SHA256。

信号生成完毕后，使用 `backtests/goldminer/main.py` 作为掘金策略的 `main.py`，配置：

```python
PROJECT_ROOT = r"E:\gtja191"  # 按实际项目位置设置
SIGNALS_DIR = "output/goldminer_multifactor/signals_rolling_corr1250_rotate60_abs0p7_top400_pandas"
MAX_SIGNAL_PERIODS = None
```

继续沿用现有回测资金、佣金万三、滑点千一及停牌/涨跌停/可卖数量保护。本次代码交付不自动生成真实信号或启动回测。
