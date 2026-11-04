# 目录约定与迁移记录

整理日期为 2026-11-04。当前维护的掘金脚本统一放在 `backtests/goldminer/`，主数据流程统一从 `scripts/` 启动。

| 原位置 | 固定位置 | 用途 |
| --- | --- | --- |
| `goldminer_open_close_probe/` | `backtests/goldminer/` | 当前开盘买入、到期收盘清仓版本 |
| 根 `main.py` | `archive/backtests/simple_csv_reference.py` | 独立 CSV 交易实验，费率与当前版本不同 |
| `goldminer_alpha95/` | `archive/backtests/goldminer_alpha95/` | 旧单因子回测及验证 |
| `goldminer_multifactor/` | `archive/backtests/goldminer_multifactor/` | 旧开盘到开盘多因子回测 |
| `goldminer_random/` | `archive/backtests/goldminer_random/` | 旧随机对照 |
| `goldminer_timestamp_test/` | `archive/backtests/goldminer_timestamp_test/` | 旧时间戳实验 |
| `gtja191_audit_20261013/` | `archive/audits/gtja191_audit_20261013/` | 旧审计、重建面板及源代码快照 |
| 根专题 Markdown | `docs/` 下同名文件 | 公式、算子、GPU、结果保存等说明 |
| 原根 `README.md` | `docs/RESEARCH_WORKFLOW.md` | 历史研究工作流程说明 |
| 根 PDF | `references/` 下同名文件 | 本地参考研报 |
| `scripts/extra_precompute_factors.py` | `scripts/step5_precompute_factors.py` | 预计算因子和IC |
| `scripts/extra_random_control_signals.py` | `scripts/generate_random_signals.py` | 随机对照信号生成 |
| `scripts/extra_local_report.py` | `scripts/report_goldminer_run.py` | 已有运行记录的报告 |

`data/`、`output/` 和 `backups/` 保留原路径，以保持已有面板、信号、回测记录及哈希清单可定位。运行目录的名称和信号文件没有在本次整理中重命名。

历史回测源码原样归档，其旧命令行中的默认项目定位不再适用于归档位置。需要复现实验时，应明确传入数据或项目路径。`scripts/audit_goldminer_run.py` 已能从归档位置调用旧资金核验函数，用于读取既有运行。

`config/settings.py` 从本机 `config/local_settings.json` 读取数据库密码，环境变量优先。当前掘金脚本从脚本同级 `local_settings.json` 读取 Token，环境变量优先。私有文件和含私有配置的旧快照保留在本机，公开仓库仅保存空白示例。
