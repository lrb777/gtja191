# GTJA191 因子研究

本仓库保存因子实现、研究脚本、当前掘金回测入口和测试。项目通过 `config/settings.py` 所在位置定位数据与结果目录，适用于 U 盘盘符改变。

```text
gtja191/
├── backtests/goldminer/       当前掘金回测，复制 main.py 到终端策略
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

研究环境可用 `pip install -r requirements.txt` 安装依赖。GPU 和图表的额外依赖分别见 `requirements-cuda13.txt`、`requirements-plot.txt`。本机数据库密码放在 `config/local_settings.json`，格式见同目录的 `local_settings.example.json`，也可以通过 `DDB_PASSWORD` 环境变量设置。

主要工作流程按下面的入口顺序执行。

```powershell
python scripts/step0_fetch_data.py
python scripts/step1_preprocess.py
python scripts/step2_compute_and_evaluate.py
python scripts/step3_neutralize_ic.py
python scripts/step4_group_backtest.py
python scripts/step5_precompute_factors.py
python scripts/step6_multifactor_rotor_signals.py --lookback 1220 --output-dir output/goldminer_multifactor/signals_5y_top200
```

当前预计算仍有待修正的股票池、IC并列排名及收益标签可观测日期问题。目录整理保存了当前实现，正式重算前应完成这些计算修正。

当前掘金入口固定为 [backtests/goldminer/main.py](backtests/goldminer/main.py)，参数及回放方式见[回测说明](backtests/goldminer/README.md)。Token 放在该目录的 `local_settings.json` 或 `GM_TOKEN` 环境变量中。复制到掘金终端时，可通过终端凭据或同名私有配置提供 Token。

本地回测信号路径仍使用 `output/goldminer_multifactor/signals_*`，已有运行记录仍在 `output/`。运行 `python -m pytest` 会只收集 `tests/` 中的当前测试。GitHub 提交前可用 `git status --short` 检查范围。
