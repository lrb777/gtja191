# 原始因子的逐日覆盖与IC有效性

> **2026-11-11 当前缓存：** `2e7dbf7180fb...`，191 个因子，状态 complete，当前只计算五日 IC。190 个因子有有效原始五日 IC；`alpha30` 全 NaN，`alpha138` 最多约 138 只股票有值。两者已从当前信号和权重中排除。完整五日 IC 的有效日数约 2809 日。最新进度见[研究进度](RESEARCH_PROGRESS.md)。

原始IC可计算，不代表全部因子、全部日期、全部股票都有有效值。应区分：原始矩阵某处有值、当天有值股票够多、当天IC可定义。

原始值可能因上市前/退市后、滚动窗口不足、停牌缺报价、零方差相关系数、零分母等原因出现NaN/Inf。即使原始量价完整，某些公式仍无法定义，例如alpha140的滚动排名连续恒定导致CORR分母为零。

Step2保存原始值供诊断，计算IC时只使用共同有限样本，不补零。

## 文件

`data/processed/factor_raw/<版本>/coverage_summary.csv` 每行一个因子，记录有值日数、整日无值日数、所有股票均有值的日数、最少/最多有效股票、NaN/Inf总数及有效五日/十日IC日数。

每个因子的`alphaXX_coverage.npy`为日期×7列，日期轴与面板一致：

| 列名 | 含义 |
| --- | --- |
| finite | 原始有限值股票数 |
| nan | 原始NaN股票数 |
| pos_inf / neg_inf | 正/负无穷值股票数 |
| signal_eligible_finite | 信号日合格且原始值有限的股票数 |
| joint_h5 / joint_h10 | 原始值与对应未来收益共同有限的股票数；当前主缓存只生成 `joint_h5`，历史缓存可能仍有 `joint_h10` |

共同样本达到20只只是必要条件；因子或收益截面是常量时，IC仍为NaN。矩阵列包含全历史股票，尚未上市的股票也在列中，因而finite不能简单与总股票数比较；signal_eligible_finite另行给出可选样本覆盖。

原始矩阵读法：

```python
with np.load('alpha140.npz') as saved:
    raw = saved['factor']
coverage = np.load('alpha140_coverage.npy')
```
