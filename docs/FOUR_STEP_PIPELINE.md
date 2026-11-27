# 四步模型分步研究入口

整理日期：2026-11-12。

项目原实现集中在 `scripts/step6_style_neutral_multifactor_weights.py`。现在提供四个独立入口和一个串行入口，计算函数集中在 `src/strategy/style_neutral_model.py`，缓存和版本校验由 `style_neutral_store.py` 管理，流程位于 `style_neutral_pipeline.py`。原完整入口仍保留并重导出原辅助函数，现有全因子等权脚本仍可使用它。

这次只整理研究结构，不加入 Lasso、不重算真实因子，也不将当前模型改成研报的原始两日模型。

## 四步及产物

| 步骤 | 独立脚本 | 主要保存结果 |
| --- | --- | --- |
| 1 | `scripts/style_neutral/step1_exposures.py` | 每个日期的残差暴露 Z、有效股票掩码、原始覆盖率、风格暴露；股票/日期/行业轴和 flags |
| 2 | `scripts/style_neutral/step2_factor_returns.py` | 各因子收益系数、行业/风格/截距系数、日期及标签到期日、样本数/秩/条件数/系数量级诊断 |
| 3 | `scripts/style_neutral/step3_predict_alpha.py` | 每个预测日的历史均值系数和全股票 Alpha，以及该预测所用最后历史日期/标签到期日 |
| 4 | `scripts/style_neutral/step4_optimize_weights.py` | 目标权重及掘金所需 schedules、calendar、entry_flags、exit_flags，附优化状态 |

每一步有独立 manifest，包含完整输入指纹、参数、上游版本和文件 SHA256。相同版本的完整结果直接复用；未完成结果只有显式 `--resume` 才继续；参数、因子顺序、股票/日期轴或上游版本不同会拒绝混用。数据按日期/因子保存小文件，避免 U 盘单文件 4GB 限制。

## 默认计算规则

- 原始因子池与旧脚本一致，排除 alpha30、alpha138；当前为 189 个。
- 沿用当前三类风格、50%原始因子覆盖阈值、中位数填补/残差标准化、普通最小二乘和旧组合优化公式。
- 持有周期仍为5日，第三步仍取最近250个五日因子收益观测，而不是研报原文的250日。
- 历史起点2015-01-01，预测起点2021-01-04，结束2026-08-31；调仓相位与旧入口一致。
- `--max-periods` 只保留前N个预测周期及其所需历史，不再计算这些预测之后的无用日期；预测所用历史与旧逻辑一致。
- 第二步在收益有效样本上回归；第一步不会根据未来收益是否缺失筛股票。
- 第三步只使用信号日之前、且标签已实现的历史回归结果，包含恰在信号日收盘实现的上一持有期；均值保留零系数和历史空观测位置的原有处理。
- 第四步须有本地 `data/raw/index_weight_000905.parquet`，分步入口不会悄悄连接数据库补文件。

## 一次运行全部步骤

在项目根目录执行：

```powershell
python scripts/style_neutral/run_pipeline.py --run-dir output/style_neutral_multifactor/research/baseline_v1
```

默认生成：

```text
output/style_neutral_multifactor/research/baseline_v1/
  01_exposures/
  02_factor_returns_ols/
  03_alpha_ols/
  04_weights_ols/
```

原来的 `output/style_neutral_multifactor/weights` 及现有回测结果不被覆盖。运行目录随项目所在盘符定位；原始因子的工作切片默认放在系统临时目录，也可用 `--work-dir D:\gtja191_work\four_step` 或 `GTJA_WORK_DIR` 指定本机路径。

先跑两个预测周期：

```powershell
python scripts/style_neutral/run_pipeline.py --run-dir output/style_neutral_multifactor/research/smoke_v1 --max-periods 2
```

这里仍需读取已有原始因子历史，但不重新计算原始因子和 IC。完整阶段重复执行会复用；若之前中断，则加 `--resume`。

## 分别运行

```powershell
python scripts/style_neutral/step1_exposures.py
python scripts/style_neutral/step2_factor_returns.py
python scripts/style_neutral/step3_predict_alpha.py
python scripts/style_neutral/step4_optimize_weights.py
```

上述默认读写 `baseline_v1`。自定义实验统一加相同 `--run-dir`。单步可用 `--output-dir` 指定另一个结果目录；第二步及以后用 `--exposures-dir` 指向第一步缓存，第三步用 `--returns-dir`、第四步用 `--alpha-dir` 选择具体上游。

例如只改变第三步的均值窗口，无需重跑前两步：

```powershell
python scripts/style_neutral/step3_predict_alpha.py --window 120 --output-dir output/style_neutral_multifactor/research/baseline_v1/03_alpha_window120
python scripts/style_neutral/step4_optimize_weights.py --alpha-dir output/style_neutral_multifactor/research/baseline_v1/03_alpha_window120 --output-dir output/style_neutral_multifactor/research/baseline_v1/04_weights_window120
```

后续加入 Lasso 时，可复用第一步、另外保存第二步系数，再依次生成第三步 Alpha 和第四步权重。当前第二步只实现 OLS，不存在尚未实现的 `--method lasso` 开关。

第四步完整结束后，将掘金 style-neutral 脚本中的 `SIGNALS_DIR` 指向对应 `04_weights_*` 目录，保留现有策略及成本配置。分步目录里的 manifest 是研究阶段清单，详细权重参数位于 `identity`、输出统计位于 `extra`；CSV文件与现有权重加载器兼容。

## 与模型修复的边界

分步版保持现有模型数值口径，供逐环节做可比实验。此前审计发现的中位数填补后置零影响正交性、收益样本筛选后的病态回归、K−1行业列复用于组合约束、净换手惩罚与全清执行口径不一致，**本次没有混入算法修订**。诊断文件可以帮助定位这些问题；后续修复应让所有比较组使用相同版本，再判断 Lasso 的增益。

本次以小样本比较拆分前后暴露、因子收益、Alpha和权重，并验证缓存续跑、版本错配/损坏拒绝和未来标签边界；没有运行真实全量计算。旧命令仍可复现实验，分步流程是后续研究的推荐入口。
