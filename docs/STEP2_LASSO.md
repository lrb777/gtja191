# 独立的 Lasso 第二步

新增入口：`scripts/style_neutral/step2_factor_returns_lasso.py`。原 OLS 第二步、第一步暴露处理、第三步预测和第四步组合优化均保持原样。这一版本用于比较第二步的因子收益估计方法，尚未运行真实数据全量计算或回测。

## 回归定义

对每个历史截面，在原第二步同一批有效收益样本上，求解：

\[
\min_{\gamma,\beta}\quad
\frac{1}{2N}\left\|y-C\gamma-Z\beta\right\|_2^2
+\lambda\sum_{j=1}^{K}|\beta_j|.
\]

- `y`：沿用原流程的五日远期收益标签及端点。
- `Z`：第一步保存的因子暴露，保持原有单位。
- `C`：截距、原流程的 K−1 个行业虚拟变量和风格暴露。
- `β`：待估计的因子收益；只有它受到 L1 惩罚。
- `γ`：行业、风格和截距收益，不受惩罚。

实现先在这个最终有效样本上，用同一组 `C` 分别残差化 `y` 和 `Z`，得到 `ỹ` 和 `Z̃`；随后用 `sklearn.linear_model.Lasso(fit_intercept=False)` 求解 `||ỹ-Z̃β||²/(2N)+λ||β||₁`，再对 `y-Zβ` 回归恢复 `γ`。这种处理与上式的联合优化等价。即使第一步已做过中性化，第二步收益缺失造成的样本变化仍可能使控制变量不再正交，因此保留这一步投影。

不额外缩放投影后的因子列，不增加系数非负、系数和为 1 等约束，也不对被选中的因子做 OLS 重估。保留所有因子列，被 Lasso 压缩的系数为零，供原第三步求历史均值；第三步会把这些零计入均值。不同截面入选因子可能不同，因此均值系数不一定同样稀疏。

## 环境

本机 `tslib` 已验证的版本：Python 3.11、NumPy 1.26.4、pandas 1.5.3、SciPy 1.17.1、scikit-learn 1.7.2。新依赖已安装，本机无需再次安装。其他机器在项目根目录运行：

```powershell
python -m pip install -c constraints-tslib-py311.txt -r requirements-lasso.txt
```

## 运行

以下命令均从项目根目录运行。若此前仅运行过旧的一体式四步脚本，需要先生成新版第一步暴露缓存；旧的一体式结果不能代替此缓存：

```powershell
python scripts/style_neutral/step1_exposures.py
```

第一步已有完整缓存时，可以直接运行新的第二步：

```powershell
python scripts/style_neutral/step2_factor_returns_lasso.py --penalty 0.0001
```

`--penalty`（别名 `--lambda`）必须显式指定，并且大于零。上面的 `0.0001` 仅是实验起点，没有经过参数选择，不代表最优值。它对应目标函数中 `RSS/(2N)` 后的 λ，不对应未经样本量归一化的 `RSS` 后的 λ。过大可能让某些截面全部因子系数为零，过小可能难以收敛。

默认读取：

```text
output/style_neutral_multifactor/research/baseline_v1/01_exposures
```

默认写入独立目录：

```text
output/style_neutral_multifactor/research/baseline_v1/02_factor_returns_lasso
```

计算中断后用相同参数和 `--resume` 续算：

```powershell
python scripts/style_neutral/step2_factor_returns_lasso.py --penalty 0.0001 --resume
```

改 λ 或其他回归参数时，请给实验指定不同的输出目录，例如：

```powershell
python scripts/style_neutral/step2_factor_returns_lasso.py --penalty 0.0005 --output-dir output/style_neutral_multifactor/research/baseline_v1/02_factor_returns_lasso_5e-4
```

参数、上游缓存或相关代码发生变化时，不允许把不同实验混写进同一目录。可用 `--run-dir` 切换整套研究目录，或用 `--exposures-dir` 指定其他第一步缓存。

## 接续第三、四步

下列命令接续默认的 Lasso 第二步输出，并将预测和权重写到各自的新目录：

```powershell
python scripts/style_neutral/step3_predict_alpha.py --returns-dir output/style_neutral_multifactor/research/baseline_v1/02_factor_returns_lasso --output-dir output/style_neutral_multifactor/research/baseline_v1/03_alpha_lasso
python scripts/style_neutral/step4_optimize_weights.py --alpha-dir output/style_neutral_multifactor/research/baseline_v1/03_alpha_lasso --output-dir output/style_neutral_multifactor/research/baseline_v1/04_weights_lasso
```

如果使用自定义第一步缓存，第三、四步还须传入同一个 `--exposures-dir`。原 `run_pipeline.py` 仍执行 OLS，不会自动切换到 Lasso。

## 检查输出

- `factor_returns.npy`、`control_returns.npy`：逐期系数，沿用原阶段接口。
- `factor_return_dates.csv`：系数日期与收益端点。
- `regression_diagnostics.csv`：λ、有效样本数、非零系数数量、迭代次数、对偶间隙、KKT 偏差及状态。
- `factor_selection.csv`：各因子非零日期数和在有效回归日期中的入选频率。
- `regressions/日期.npz`：逐期缓存；`manifest.json` 记录参数、环境、代码及上游指纹。
- `failures/日期.json`：求解失败时保存的诊断。

延续原样本保护：第一步无有效暴露或收益有效样本少于 50 的日期记录为无效，不伪造因子收益。求解出现收敛警告、独立对偶间隙或 KKT 检查失败时立即停止，阶段不标记完成，也不退回 OLS；已完成日期可以续算。全零系数本身是合法 Lasso 解，需检查是否有预测价值，不能仅凭求解成功判断组合有效。

本版固定 λ，不根据整个回测区间收益自动调参。后续若比较多个 λ，应只用训练期及按时间划分的验证集选择，保留独立测试期。Lasso 能压缩系数并缓解共线性带来的不稳定，但不保证收益高于等权；高度相关因子之间的具体入选结果也可能不稳定。

参考：[scikit-learn 1.7 Lasso 官方定义](https://scikit-learn.org/1.7/modules/generated/sklearn.linear_model.Lasso.html)。
