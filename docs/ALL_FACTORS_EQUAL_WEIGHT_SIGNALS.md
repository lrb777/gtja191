# 全因子等权交易信号

脚本：`scripts/step6_all_factors_equal_weight_signals.py`。

本版本按 2026-11-11 确定的口径生成掘金信号：**原始因子值 → 截面 zscore → 历史五日 IC 定方向 → 全部因子等权 → 股票等额持仓**。只生成信号，不计算原始因子、不发送订单。

## 固定的比较条件

- 从 `output/style_neutral_multifactor/weights/manifest.json` 读取因子名单及缓存指纹，要求与当前全部可用原始因子一致。当前为 189 个，排除 alpha30、alpha138。
- 从同目录 `schedules.csv` 读取调仓日期和买卖端点，当前 274 期：2021-01-04 至 2026-08-21。日历保留最后 T+6 观察日 2026-08-31。
- 信号日股票池沿用四步模型：真实报价有效、满足上市天数要求、flags 可交易、行业已知、规模/20日动量/20日波动率有效，至少 50% 原始因子为有限值。风格数据在这里仅用于对齐股票池，不做中性化。
- 不用未来收益是否有效筛选信号日股票。
- 默认前 400 只、每只等额。候选数默认也为 400，与旧 raw-corr 脚本实际导出行为一致。并不强制复用四步模型已选出的股票，比较的是相同可选股票池。
- T 日收盘冻结信号，T+1 开盘买，T+5 清仓，T+6 才买下一期。输出中的 `exit_order_date` 是 T+5；`exit_date` 保留旧格式的 T+6 观察日标签，现有掘金加载器会正确解析。

本版本对齐因子池、股票候选总体和调仓样本。按用户选择，仍采用原始值和历史 IC，四步模型则采用残差暴露和历史因子收益；二者的暴露、方向估计和持仓约束仍不同，不能称作只修改一个因子权重参数的对照。

## 因子组合规则

每 60 个交易日更新方向，回看此前 732 个交易日的缓存五日 IC；沿用旧脚本的半开区间 `[T-5-732, T-5)`，避免使用尚未实现的收益标签。每个因子至少需要 20 个有效 IC，且均值不为 0，否则明确报错，不借用未来数据、不静默删因子。

方向在相邻更新日之间固定。设方向为 `s_j=sign(mean(IC_j))`，信号日有效样本中第 j 个原始因子的截面均值和总体标准差为 `mu_j`、`sigma_j`：

`score_i = sum_j [s_j * (x_ij-mu_j)/sigma_j] / 189`

- 每个因子只用当前股票池里该因子的有限值计算 zscore。
- 缺失/无穷值对应贡献为 0；常量或不足两个有效值的因子对应贡献为 0，并记入诊断。
- 分母始终为全部因子数，不按每只股票有效因子数重新分配权重。
- 用等比例缩放后计算 zscore，避免极大原始值使方差运算溢出；不增加缩尾、排名替换等变换。
- 排序相同分数时沿用股票轴顺序，保证重复运行结果稳定。

## 本地运行

在项目根目录、已安装本项目依赖的 Python 环境运行：

```powershell
python scripts/step6_all_factors_equal_weight_signals.py
```

首次需要依次读取 189 个原始因子缓存。只把调仓日切片保存到工作矩阵，当前约 2.26 GB，不会新建 23.69 GB 的全日期矩阵。默认工作目录在系统临时目录下的 `gtja191_work`；已有 `GTJA_WORK_DIR` 环境变量时优先使用它。可指定有足够空间的本机目录：

```powershell
python scripts/step6_all_factors_equal_weight_signals.py --work-dir "D:\gtja191_work"
```

工作矩阵记录完整缓存指纹、因子顺序、股票轴和调仓日期；读取中断后，使用相同参数重新运行会从已完成因子继续。TopN 或 IC 参数变化不需要重新读取相同调仓日切片。

只验证前两期：

```powershell
python scripts/step6_all_factors_equal_weight_signals.py --max-periods 2 --output-dir output/goldminer_multifactor/signals_all_raw_equal_weight_smoke
```

改为前 300 只：

```powershell
python scripts/step6_all_factors_equal_weight_signals.py --top-n 300
```

相应默认输出目录会变为 `signals_all_raw_equal_weight_top300`。已有输出不会覆盖；要保留同名结果时，为新运行指定其他 `--output-dir`。

## 输出与掘金使用

默认输出：`output/goldminer_multifactor/signals_all_raw_equal_weight_top400/`。

| 文件 | 内容 |
| --- | --- |
| `targets.csv` | 每期股票、排名、合成分数、等额目标权重及原始覆盖率 |
| `schedules.csv` | 每期信号日、T+1、T+5、T+6、持仓和候选数量 |
| `calendar.csv` | 回测交易日历 |
| `entry_flags.csv` | 候选股票入场日状态 |
| `exit_flags.csv` | 所有候选并集在全部退出日的状态，支持残仓处理 |
| `factor_directions.csv` | 每次更新时的 IC 均值、有效天数、方向、带符号等权系数 |
| `sample_diagnostics.csv` | 每期样本数量、股票名单摘要、不可用因子数 |
| `factor_diagnostics.csv` | 每期每因子的有限股票数及截面状态 |
| `manifest.json` | 参数、版本、参考实验及文件 SHA256 |

完整文件先写入目标目录旁的临时目录，成功后才发布为指定输出目录；现有结果不会被覆盖。

使用现有 `backtests/goldminer/main.py`，将其中变量改为：

```python
SIGNALS_DIR = "output/goldminer_multifactor/signals_all_raw_equal_weight_top400"
MAX_SIGNAL_PERIODS = None
```

复制更新后的 `main.py` 到掘金策略目录并重新加载。单边佣金万三、滑点千一继续由现有掘金脚本设置，信号文件不自行扣费。`targets.csv` 中的分数为合成因子分数，不是预测收益率。

若显式增加 `--candidate-n`，掘金会在信号日按可用行情顺延选择 TopN；这会改变默认比较条件，应作为另一版本保存。入场日执行过滤仍沿用现有脚本，不自行补位。
