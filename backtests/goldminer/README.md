# 掘金回测入口

当前有两套掘金回测脚本，都必须复制到掘金终端策略目录并命名为 `main.py`；终端只执行这个文件名。

| 脚本 | 信号格式 | 用途 |
| --- | --- | --- |
| `backtests/goldminer/main.py` | `targets.csv` | Top400 等权目标名单 |
| `backtests/style_neutral/main.py` | `weights.csv` | style-neutral 连续目标权重 |

Token 通过终端参数、`GM_TOKEN` 环境变量或脚本同级的 `local_settings.json` 提供。私有配置的格式见 `local_settings.example.json`，由 Git 忽略。

T 日收盘后冻结因子信号。T+1 09:30 提交买单，以当日开盘价作为限价基准。T+5 的 14:55 提交市价清仓单，使用掘金 `backtest_match_mode=1`。收盘后生成下一期信号，T+6 09:30 才提交新买单，预算按届时可用现金确定。

当前版本为 v1.3 精简交易版本，打印逐期交易概况和引擎指标。旧版逐笔事件与审计脚本保存在本地历史归档中。14:55 路线的成交价仍需结合终端导出核对。

当前线性加权 IC Top5 等权入口：

```python
SIGNALS_DIR = "output/goldminer_multifactor/signals_rotate_top5_corr1_aligned_top400_iclinear"
MAX_SIGNAL_PERIODS = None
```

style-neutral 目标权重入口：

```python
SIGNALS_DIR = "output/style_neutral_multifactor/research/baseline_v1/04_weights_lasso"
MAX_SIGNAL_PERIODS = None
```

`MAX_SIGNAL_PERIODS=2` 可先运行前两期，`None` 使用全部信号。相对信号路径按 `PROJECT_ROOT` 定位。U 盘盘符变化后需同步修改显式设置的 `PROJECT_ROOT`。当前等权信号每期 400 只；style-neutral 每期 412~440 只，权重从 `weights.csv` 读取。

当前实际结果、成本口径和归因见[研究进度](../../docs/RESEARCH_PROGRESS.md)。

多因子轮动信号生成：

```powershell
python scripts/step6_signal_generator.py --mode rotate --n-factors 5 --ic-ranking linear --max-correlation 1.0
```

每 60 个交易日按过去 1250 日内已到期的五日 IC 线性加权均值绝对值选前五。因子按方向做截面标准化后等权组合，每期输出 400 只股票。

Style-neutral 的当前权重生成见 [Lasso 四步流程](../../docs/STEP2_LASSO.md)。

信号目录中的 `entry_flags.csv` 和 `exit_flags.csv` 来自 `stock_flags`：
- 信号日已剔除 ST、停牌、收盘涨跌停；
- 09:30 入场再剔除 ST、停牌、开盘涨跌停，且先查 flags，再查开盘价；
- 14:55 退出遇到停牌/跌停不卖，保留残仓；
- `exit_flags.csv` 覆盖所有历史目标股票在每个卖出执行日（`exit_order_date`，T+5 14:55）的状态，因此不在当期目标中的残仓也能按当日 flags 判断是否能卖。

初始资金默认5000万元，投资比例99%，单边佣金万三，滑点千一。数据、信号及结果的固定目录见根 README.md 与 `docs/DIRECTORY_LAYOUT.md`。
