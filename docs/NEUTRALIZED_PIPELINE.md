# 原始IC与中性化IC的独立流程

> **2026-11-11 当前状态：** 主实验已切到原始因子和五日 IC，`PREDICTION_HORIZONS=(5,)`。最新原始缓存为 `2e7dbf7180fb...`，191 个因子；`alpha30` 全 NaN 无效，`alpha138` 稀疏，当前信号和 style-neutral 权重实际使用 189 个。Step3 中性化缓存保留为历史和对照，当前不再作为下游输入。最新进度见[研究进度](RESEARCH_PROGRESS.md)。

## 运行顺序

完成Step1后执行：

```powershell
python scripts/step2_compute_and_evaluate.py
python scripts/step3_neutralize_ic.py
```

Step2只计算原始因子值、原始 IC 和覆盖统计，不读取行业文件、不做中性化；当前配置只计算五日 IC。Step3只读取Step2已经完成且版本匹配的原始缓存，不调用因子公式。

Step5是Step2的兼容入口，不需要额外运行。Step4 仍使用 Step3 的中性化缓存；当前 Step6 多因子轮动、ICIR、小市值和 style-neutral 使用 Step2 的原始缓存。原有CPU/CUDA/auto、输出目录、同版本断点恢复参数继续有效。Step3的OLS使用CPU，IC可使用所选后端。

## 输出与版本

| 内容 | 保存位置 |
| --- | --- |
| 原始IC汇总 | `output/factor_summary_raw.csv`、`output/ic_results_raw.json` |
| 中性化IC汇总 | `output/factor_summary_neutralized.csv`、`output/ic_results_neutralized.json` |
| 原始缓存 | `data/processed/factor_raw/<版本>/` |
| 中性化缓存 | `data/processed/factor_neutralized/<版本>/` |

原始缓存中的`alphaXX.npz`以键`factor`保存原始矩阵，采用无损压缩，保留原始NaN/Inf；当前`alphaXX_ic.npy`保存逐日五日IC。即使alpha30全NaN，也保存其矩阵供诊断。`alphaXX_coverage.npy`保存逐日覆盖，列名在`coverage_columns.json`；`coverage_summary.csv`给出每个因子的全期覆盖概况。

中性化缓存的`alphaXX.npy`保存OLS残差；历史缓存可能仍包含`ic_h5.npy`、`ic_h10.npy`，当前主流程只使用五日。`daily_ic.npy`仍仅每5个交易日保留五日IC，`sample_ic.json`仍为2016—2020样本方向。

原始指纹包含面板、日期、股票轴、因子/算子与原始计算代码，不包含行业文件和Step3中性化实现。中性化指纹绑定原始缓存版本、行业文件和中性化实现。因此修改中性化方法只重跑Step3即可；面板或原始因子公式变化则先更新Step2。

两个阶段均逐因子原子写入，完成后才发布各自latest.json。写入失败立即停止，未完成或损坏的缓存不能进入下游。旧的summary检查点不能代替原始或中性化矩阵。盘符不进入版本身份，U盘从E改为G后可以继续使用相同文件。

## 公式与缺失

五日收益为C[t+5]/O[t+1]−1；历史十日收益为C[t+10]/O[t+1]−1。当前主流程只计算五日。使用未填充真实报价，IC在因子、收益共同有限的股票集合上计算平均秩Spearman；至少20只，两侧均需非零截面方差。

中性化仍为逐日等权OLS：行业哑变量、ln(circ_mv)和截距，取残差；不增加去极值或标准化，不改变静态行业映射。回归输入同时排除NaN和Inf，至少50只股票；使用lstsq处理缺行业或秩亏。真正的求解失败会显式报错，不再静默丢弃整日。公式自身无法定义的缺失仍保留。

## 现有结果和空间

旧factor_all为历史原始版本，旧187因子中性化缓存和组合结果均保留。它们没有新版原始矩阵，不能直接代替Step2；独立步骤和修复后的OLS会生成新版本。已有信号、回测和组合名单不会自动改变，需新缓存完成后重新生成。

原始矩阵压缩后的实际大小取决于数据，无法事先保证压缩率。一套5464×3079×190的未压缩float64矩阵约25.6GB，中性化缓存仍接近这个量级；运行前应留足新缓存空间。本次拆分不删除旧数据，也不自动启动全量计算。
