# 算子层缺失值规则（2026-10-20）

本文件是当前基础算子的执行契约。适用于 `src/lib/ts_operators.py`、`cross_section.py`、`special.py`；不代表191个因子公式或汇总输出的所有缺失处理已经统一。

| 场景 | 规则 |
|---|---|
| 输入NaN、+Inf、−Inf | 统一视为缺失NaN；不修改调用者传入数组 |
| 算术溢出、无定义运算 | 输出NaN，不输出Inf、不补0 |
| 固定n日窗口 | 完整n个交易日内相关输入必须全部有效；不跳过缺失，不缩短窗口 |
| 窗口不足或包含缺失 | 输出NaN；缺失移出窗口后自然恢复 |
| SUM、MEAN、STD、COVIANCE、CORR、极值、PROD、TSRANK、WMA、DECAYLINEAR、HIGHDAY/LOWDAY | 均遵循完整窗口规则；PROD不再把缺失当1，极值不再忽略缺失 |
| STD/COVIANCE的真实常量输入 | 方差、协方差为真实0（满足完整窗口与自由度要求） |
| CORR任一序列为常量 | 相关系数不可定义，输出NaN |
| SCALE | 每日使用有限股票；少于2只或截面常量时输出NaN |
| RANK | 每日只排有限值，并列平均、归一化[0,1]；单个有效值沿用0.5，全缺失NaN |
| REGBETA/REGRESI | 默认完整n对有效观测、含截距；X常量时NaN，窗口参数至少2 |
| SMA | 缺失当日NaN，并重置该股递推状态；下一有效值作为新初值，不跨缺口续算 |
| DELAY/DELTA | 只要求实际使用的滞后端点有效；不额外要求中间每天完整；不足滞后长度时NaN |
| WHERE/COUNT/SUMIF/FILTER条件 | 三态：有限非零为True，0为False，NaN/Inf为未知；未知不能转成False |
| 条件分支 | 条件已知时只要求被选中的分支有效；未选分支的缺失不影响结果 |
| FILTER | 每只股票独立；发出信号后抑制后续n−1日，缺失当日NaN |

SMA示例：输入 `[1, 2, NaN, 4, 5]`，`SMA(..., 3, 1)` 输出 `[1, 4/3, NaN, 4, 13/3]`。缺口后的4是新一段初值。

## 主动筛选与缺失的区别

条件回归必须显式传 `selection=`，不能把未选中的数据写成NaN再让回归偷偷跳过。
该接口仍要求完整n日的条件均已知；True日的X/Y必须有效；False日不使用X/Y；至少选中2对且X有变异才估计。
REGRESI在最新一天未被选中时输出NaN。Alpha149的下跌日回归已经适配该接口，数学筛选条件不变。

如果调用者已经执行 `close > previous_close`，NumPy会把缺失比较变成False，之后的COUNT无法恢复原始缺失。
调用条件算子前，应保留三态，例如：

```python
known = np.isfinite(close) & np.isfinite(previous_close)
cond = np.where(known, (close > previous_close).astype(float), np.nan)
result = COUNT(cond, 20)
```

## 有效数据的既有约定与修正

- WMA保留按时间由旧到新`n, ..., 1`的权重；DECAYLINEAR纠正为由旧到新`1, ..., n`，最近日权重最大。
- TSRANK保留现行`窗口中小于等于当日值的个数/n`，包括并列和n=1的现行定义；本次只统一其缺失规则。
- HIGHDAY/LOWDAY保留窗口中首次出现的极值位置；SUMAC保留现有SUM别名语义。
- DTM/DBM恢复2026-10-13已经确认并部署过、后被回滚的研报字面修复：条件比较今开盘与昨开盘；上涨分支取`max(HIGH-OPEN, OPEN-昨OPEN)`，下跌分支取`max(OPEN-LOW, OPEN-昨OPEN)`。DBM保留原文第二项的方向，未采用反向缺口候选。缺失规则按真实依赖和选中分支执行，未使用的CLOSE不影响结果。

## 尚未覆盖的层级

因子函数内直接比较、`np.where`或显式把NaN改0的历史写法，无法全部由算子自动纠正，需逐因子复核。此次只对Alpha149做必要的接口适配。
IC汇总中有效天数不足10时仍会输出0且n=0；中性化OLS的异常值处理也未在本次改动。

运行测试请指定 `python -m pytest tests -q`，避免把依赖真实面板的测速脚本当作测试收集。更新代码不等于旧面板和结果已重算。
