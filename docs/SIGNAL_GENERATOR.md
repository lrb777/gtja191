# 统一信号生成入口

脚本：`scripts/step6_signal_generator.py`

固定单因子、轮动单因子和轮动多因子共用一个入口，都对齐参考信号
`signals_rolling_corr1250_rotate60_abs0p7_top400_pandas` 的调仓日和股票样本
构造。因子候选池为 189 个可用原始因子，排除 alpha30、alpha138。

## 命令

```powershell
# 固定单因子：alpha159，方向每个因子旋转日按历史成熟五日 IC 符号更新
python scripts/step6_signal_generator.py --mode fixed --factor alpha159

# 轮动单因子：每个旋转日按 IC 绝对值选第一
python scripts/step6_signal_generator.py --mode rotate --n-factors 1

# 当前基线，线性加权 IC 排名前五
python scripts/step6_signal_generator.py --mode rotate --n-factors 5 --ic-ranking linear --max-correlation 1.0

# 轮动多因子：按 IC 排序后取前 5，并采用源信号的相关性筛选结果
python scripts/step6_signal_generator.py --mode rotate --n-factors 5 --max-correlation 0.7

# 全部 189 因子等权，不做相关性筛选
python scripts/step6_signal_generator.py --mode rotate --n-factors 189 --max-correlation 1.0
```

## 已生成结果

| 信号 | 目录 | 每期股票 | 期数 |
| --- | --- | ---: | ---: |
| 固定 alpha159 | `output/goldminer_multifactor/signals_fixed_alpha159_aligned_top400` | 400 | 274 |
| 轮动单因子 | `output/goldminer_multifactor/signals_rotate_top1_aligned_top400` | 400 | 274 |
| 当前基线，线性加权 IC Top5 | `output/goldminer_multifactor/signals_rotate_top5_corr1_aligned_top400_iclinear` | 400 | 274 |
| 轮动五因子，相关性 0.7 | `output/goldminer_multifactor/signals_rotate_top5_corr0p7_aligned_top400` | 400 | 274 |

## 规则

- 因子池：189 个可用原始因子；
- 因子旋转：沿用参考信号的 60 个交易日节奏；
- IC 窗口：1250 个交易日，只使用已成熟五日标签；
- 方向：每个旋转日按该因子的历史 IC 均值符号判断；
- 固定单因子：因子固定，方向仍然可以随旋转日改变；
- 轮动单因子：每个旋转日按 IC 绝对值选一个因子；
- 轮动多因子：按 IC 排序，`--max-correlation 0.7` 使用源信号已完成的相关性筛选顺序，取前 N 个；
- 单因子 TopN 等权：排序不受标准化影响，脚本仍统一使用截面 zscore；
- 多因子：每个因子分别做截面 zscore，再按方向等权相加；
- 股票选择：top400，股票等权；
- 执行：T+1 开盘买入，T+5 14:55 清仓。

## 限制

`--max-correlation` 目前支持：

- `0.7`：复用源信号的相关性筛选结果；
- `1.0`：不筛选相关性，直接按 IC 选择前 N 个。

其他阈值需要重新计算相关性矩阵，当前统一入口不直接支持。固定单因子和单因子轮动不需要相关性阈值。

## 回测

将 `backtests/goldminer/main.py` 的 `SIGNALS_DIR` 改为对应输出目录，例如：

```python
SIGNALS_DIR = "output/goldminer_multifactor/signals_fixed_alpha159_aligned_top400"
```

复制为掘金终端策略目录的 `main.py`，清除 `__pycache__` 后重新加载。
