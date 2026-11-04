# 掘金回测当前入口

当前维护脚本固定为 `backtests/goldminer/main.py`。将它复制到掘金终端策略目录的 `main.py`，通过终端参数、`GM_TOKEN` 环境变量或脚本同级的 `local_settings.json` 提供 Token。私有配置的格式见 `local_settings.example.json`。私有配置由 Git 忽略。

T 日收盘后冻结因子信号。T+1 09:30 提交买单，以当日开盘价作为限价基准。T+5 的 14:55 提交市价清仓单，使用掘金 `backtest_match_mode=1`。收盘后生成下一期信号，T+6 09:30 才提交新买单，预算按届时可用现金确定。

当前版本为 v1.3 精简交易版本，打印逐期交易概况和引擎指标。旧版逐笔事件与审计脚本保存在本地历史归档中。14:55 路线的成交价仍需结合终端导出核对。

```python
SIGNALS_DIR = "output/goldminer_multifactor/signals_5y_top200"
MAX_SIGNAL_PERIODS = None
```

`MAX_SIGNAL_PERIODS=2` 可先运行前两期，`None` 使用全部信号。信号路径由项目根目录定位，U 盘盘符改变后仍可定位。当前默认信号的目标数量为200、候选数量为500，实际目标数量从调仓表读取。

初始资金默认5000万元，投资比例99%，单边佣金万三，滑点千一。数据、信号及结果的固定目录见根 README.md 与 `docs/DIRECTORY_LAYOUT.md`。
