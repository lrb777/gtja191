# GTJA191 因子研究

本仓库保存因子实现、研究脚本、当前掘金回测入口和测试。项目通过 `config/settings.py` 所在位置定位数据与结果目录，适用于 U 盘盘符改变。

```text
gtja191/
├── backtests/goldminer/       Top400 等权目标名单掘金回测
├── backtests/style_neutral/   style-neutral 连续目标权重掘金回测
├── config/                   公共配置及本机私有配置
├── src/                      因子、算子、数据处理和计算后端
├── scripts/                  数据、IC、信号生成和结果检查入口
├── tests/                    当前研究代码测试
├── docs/                     公式审计、操作说明和目录约定
├── data/                     本地原始数据、面板及因子缓存
├── output/                   本地信号、运行记录和研究结果
├── archive/                  本地历史回测和旧审计快照
├── backups/                  本地修改前备份
└── references/               本地研报及参考 PDF
```

`data/`、`output/`、`archive/`、`backups/`、参考 PDF 和私有配置由 Git 忽略。它们保留在本机，克隆仓库后应从自己的数据副本恢复。目录迁移记录和各脚本用途见[目录约定](docs/DIRECTORY_LAYOUT.md)。

当前研究基线为线性加权 IC Top5 等权，每期选择 400 只股票。基线、对照信号与本地归档的位置见[目录约定](docs/DIRECTORY_LAYOUT.md)。

研究环境可用 `pip install -r requirements.txt` 安装依赖。GPU 和图表的额外依赖分别见 `requirements-cuda13.txt`、`requirements-plot.txt`。本机数据库密码放在 `config/local_settings.json`，格式见同目录的 `local_settings.example.json`，也可以通过 `DDB_PASSWORD` 环境变量设置。

研究分为两个独立计算步骤：**Step2 计算并保存原始因子与原始IC；Step3 读取原始缓存，计算行业、市值中性化值与中性化IC**。Step5 是原始预计算的兼容入口，等同 Step2。当前主实验使用 Step2 的原始缓存和五日 IC；Step3 中性化缓存保留为历史结果和对照，不再是当前信号与 style-neutral 权重的输入。当前 `PREDICTION_HORIZONS=(5,)`。

```powershell
python scripts/step0_fetch_data.py
python scripts/step1_preprocess.py
python scripts/step2_compute_and_evaluate.py
python scripts/step6_signal_generator.py --mode rotate --n-factors 5 --ic-ranking linear --max-correlation 1.0
python scripts/step6_style_neutral_multifactor_weights.py
```

已有最新面板时，从 Step2 开始。原始IC汇总为 `output/factor_summary_raw.csv`；中性化IC汇总为 `output/factor_summary_neutralized.csv`。逐因子结果先写入唯一运行目录，平面文件被占用不影响完整运行结果保存。最新原始缓存为 `data/processed/factor_raw/2e7dbf7180fb.../`，191 个因子；`alpha30` 无效、`alpha138` 稀疏，当前实际使用 189 个。

原始矩阵无损压缩保存在 `data/processed/factor_raw/<版本指纹>/`，同时保存 IC 及逐日覆盖统计；当前只计算五日 IC。中性化矩阵与IC保存在 `data/processed/factor_neutralized/<版本指纹>/`。修改中性化方法或行业文件只需重跑 Step3；原始因子、算子或面板改变才需要先更新 Step2。

最新研究进度、实际回测结果和归因结论见[研究进度](docs/RESEARCH_PROGRESS.md)；固定/轮动单因子和轮动多因子的完整说明见[统一信号生成](docs/SIGNAL_GENERATOR.md)。

## 统一信号生成

固定单因子、轮动单因子和轮动多因子使用同一个入口：

```text
scripts/step6_signal_generator.py
```

```powershell
# 固定单因子：因子固定，方向在每个因子旋转日按历史五日 IC 符号更新
python scripts/step6_signal_generator.py --mode fixed --factor alpha159

# 轮动单因子：每个旋转日按普通 IC 均值的绝对值选 Top1
python scripts/step6_signal_generator.py --mode rotate --n-factors 1

# 轮动单因子：每个旋转日按线性加权 IC 均值的绝对值选 Top1
python scripts/step6_signal_generator.py --mode rotate --n-factors 1 --ic-ranking linear

# 当前基线，线性加权 IC 排名前五
python scripts/step6_signal_generator.py --mode rotate --n-factors 5 --ic-ranking linear --max-correlation 1.0

# 轮动多因子：每个旋转日按 IC 选 top5，并使用相关性 0.7 筛选
python scripts/step6_signal_generator.py --mode rotate --n-factors 5 --max-correlation 0.7

# 轮动多因子：ICIR 准入、线性加权排名、相关性去重
python scripts/step6_signal_generator.py --mode rotate --n-factors 5 --max-correlation 0.7 --ic-ranking linear --min-abs-icir 0.4

# 全部 189 个可用因子等权（关闭相关性筛选）
python scripts/step6_signal_generator.py --mode rotate --n-factors 189 --max-correlation 1.0
```

已有输出目录时脚本不会覆盖；需要重新生成时请加 `--output-dir` 指定新目录。

默认输出目录：

| 模式 | 输出目录 |
| --- | --- |
| 固定 alpha159 | `output/goldminer_multifactor/signals_fixed_alpha159_aligned_top400` |
| 轮动单因子 | `output/goldminer_multifactor/signals_rotate_top1_aligned_top400` |
| 轮动单因子，线性加权 IC | `output/goldminer_multifactor/signals_rotate_top1_aligned_top400_iclinear` |
| 当前基线，线性加权 IC Top5 | `output/goldminer_multifactor/signals_rotate_top5_corr1_aligned_top400_iclinear` |
| 轮动五因子，相关性 0.7 | `output/goldminer_multifactor/signals_rotate_top5_corr0p7_aligned_top400` |

约定：

- 因子池为 189 个可用原始因子，排除 alpha30、alpha138；
- 因子旋转日沿用参考信号的 60 个交易日节奏，IC 窗口为 1250 个交易日；
- 固定单因子的方向可以在不同旋转日发生变化；
- 单因子 TopN 等权不要求标准化；多因子逐日截面标准化后按方向等权；
- `--n-factors` 只是上限，设置 189 且使用 `--max-correlation 1.0` 才表示全部 189 个因子等权；
- `--max-correlation` 当前支持 `0.7`（复用源信号相关性筛选）和 `1.0`（不筛选）；其他阈值需要重新计算相关性矩阵。

默认 `--ic-ranking mean` 按普通 IC 均值排名。设为 `linear` 时，在同一 1250 个交易日窗口内，只使用截至轮换日收盘已结算的五日 IC，权重由旧到新按交易日位置线性递增。先对带符号的 IC 求加权均值，再取绝对值排名。买高还是买低仍取普通均值的符号，默认每期 400 只股票等权。线性加权信号的 `factor_selection.csv` 同时记录普通均值 `ic_mean` 和加权均值 `ic_weighted_mean`。`--min-abs-icir` 先按同一窗口的绝对 ICIR 筛除候选因子。轮动多因子可以同时启用相关性筛选，脚本复用参考信号的每日相关性缓存，按筛选和排名后的新顺序重新去重。

回测时把 `backtests/goldminer/main.py` 的 `SIGNALS_DIR` 改为对应输出目录，复制为掘金策略目录的 `main.py`。

旧 `factor_all/` 和旧中性化缓存保留，不会直接转换为新版原始缓存。缓存、公式和运行方法见[研究流程](docs/NEUTRALIZED_PIPELINE.md)；“每个截面是否有效”的判断见[原始覆盖统计](docs/RAW_FACTOR_COVERAGE.md)。

Step4 使用同批中性化因子值，继续沿用固定 20 因子名单及既定方向；它不会自动根据新 IC 改名单。Step6 的当前多因子轮动、ICIR、小市值和 style-neutral 实验使用原始因子缓存及五日 IC；历史 Step6 规则仍在对应脚本中保留。

当前掘金入口有两套：

- [backtests/goldminer/main.py](backtests/goldminer/main.py)：读取 `targets.csv`，执行当前 Top400 等权信号；
- [backtests/style_neutral/main.py](backtests/style_neutral/main.py)：读取 `weights.csv`，执行 style-neutral 目标权重。

参数及回放方式见[回测说明](backtests/goldminer/README.md)。Token 放在对应目录的 `local_settings.json` 或 `GM_TOKEN` 环境变量中。复制到掘金终端时，脚本必须命名为 `main.py`；终端只执行这个文件名。

本地回测信号路径仍使用 `output/goldminer_multifactor/signals_*` 和 `output/style_neutral_multifactor/weights`，已有运行记录仍在 `output/`。运行 `python -m pytest` 会只收集 `tests/` 中的当前测试。GitHub 提交前可用 `git status --short` 检查范围。
