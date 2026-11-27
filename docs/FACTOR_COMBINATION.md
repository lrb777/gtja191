# 固定训练期的低相关因子等权组合

> **2026-11-11 当前状态：** 本文固定训练期、中性化因子等权组合是历史实验。当前主实验已改为原始因子（189 个）和 style-neutral 四步目标权重；两者不能直接混用。当前进度和实际回测结果见[研究进度](RESEARCH_PROGRESS.md)。

当前实验使用 **2015—2020 年**中性化五日 IC，沿用每 5 个交易日采样。按平均 IC 绝对值降序，依次检查候选与每个已选因子的训练期每日截面 Spearman 相关系数绝对值的均值；超过 **0.5** 时跳过并顺延，直到选满 5 个。

缺失处理：训练窗口共 293 个采样日，当前缓存最大有效覆盖为 289 日（2015 年初 4 个采样日共同缺失）。IC 覆盖不足 289 日的候选自动跳过；相关检查也要求完整的 289 个有效日期。单日相关至少 20 只共同有效股票。

## 筛选和检查尺度

在项目根目录运行：

```powershell
python scripts/select_factor_combination.py `
  --start 2015-01-01 `
  --end 2020-12-31 `
  --horizon 5 `
  --n-factors 5 `
  --max-correlation 0.5 `
  --min-dates 289 `
  --output-dir output/factor_combination/fixed_2015_2020_h5_k5_corr050
```

脚本现在直接读取最新的已完成中性化缓存 `data/processed/factor_neutralized/latest.json`，跳过 raw cache/当前代码签名校验；适合直接复用已经算好的中性化因子值。结果保存在 `--output-dir`，脚本输出 IC 排序、顺延决策、相关性检查、数值尺度和 `selection.json`，不修改既有因子或 IC 缓存。

## 合成

尺度检查确认需要标准化后，可以复用上一步的选择结果：

```powershell
python scripts/select_factor_combination.py `
  --selection-file output/factor_combination/fixed_2015_2020_h5_k5_corr050/selection.json `
  --combine zscore
```

方向按训练期 IC 符号冻结。每天取全部入选因子共同有效、且有真实报价并满足上市记录条件的股票，逐个做截面 Z-score 后等权平均。不填补缺失，不按每只股票缺失情况重新分配权重。共同样本不足 20 只或某分量标准差为零，该截面保持缺失。本实验不使用施密特正交化。

默认文件 `composite_factor.npy` 为完整日期×股票矩阵，同时保存 `dates.npy`、`stocks.npy` 及 SHA256 校验清单。`--combine raw` 只用于明确需要原尺度平均的对照，不能与 Z-score 结果混用。

## 生成交易信号

合成因子生成后，用 `step6_composite_signals.py` 生成与掘金回测入口兼容的冻结信号：

```powershell
python scripts/fetch_stock_flags.py
python scripts/step6_composite_signals.py `
  --composite-dir output/factor_combination/fixed_2015_2020_h5_k5_corr050_composite `
  --output-dir output/goldminer_multifactor/signals_composite_top200_tradable
```

输出 `manifest.json`、`schedules.csv`、`targets.csv`、`calendar.csv`、`entry_flags.csv`、`exit_flags.csv`，每期目标 200、候选 500。信号日剔除 ST、停牌、收盘涨跌停和缺失 flags；入场日剔除 ST/停牌/开盘涨跌停；退出日停牌/跌停不卖、保留残仓。`backtests/goldminer/main.py` 的 `SIGNALS_DIR` 已指向该目录，回测命令为：

```powershell
python backtests/goldminer/main.py
```

## 当前结果

2026-11-06 的 2015—2020、h5、阈值 0.5、缺失跳过的结果位于：

`output/factor_combination/fixed_2015_2020_h5_k5_corr050/`

入选因子（各 20%）：

| 因子 | 方向 | 2015-2020 h5 IC 均值 |
|---|---:|---:|
| alpha71 | -1 | -0.06382 |
| alpha159 | -1 | -0.06330 |
| alpha42 | +1 | +0.05383 |
| alpha83 | +1 | +0.04768 |
| alpha70 | -1 | -0.04518 |

五因子两两平均绝对相关性最高为 alpha70 vs alpha159 = 0.4351，全部低于 0.5。alpha140 因 IC 覆盖 273/289 被跳过；此前含 alpha140 的 2016—2020、阈值 0.7 结果是历史实验。

该结果使用现有 187 因子中性化缓存 `500dd4e0...`。alpha120、alpha138、alpha171 需要修复公共中性化实现后，在独立版本中统一重算再重新筛选；不能单独追加到旧缓存。alpha30 仍无有效原始值。拆分原始/中性化步骤及修复 OLS 后的版本，需要先完成 Step2 和 Step3 再重新筛选。
