> 这是目录整理前的研究流程说明。当前入口和目录见项目根 README.md，当前研究进度见[研究进度](RESEARCH_PROGRESS.md)。

# GTJA Alpha191 因子复现

复现国泰君安《基于短周期价量特征的多因子选股体系》（2017年6月）中的191个Alpha因子。

## 项目概况

- **数据范围**：2014-01-01 ~ 2026-08-31，现有全A股面板累计5808只（沪、深、北交所）
- **数据源**：DolphinDB（`dfs://d1_day`），含OHLCV、复权因子、市值、涨跌停等
- **基准指数**：中证500（000905.SH）
- **因子实现**：191个Alpha因子，numpy向量化，基于 `sliding_window_view`
- **IC分析**：Rank IC（Spearman），3时间段 × 2收益周期（5日、10日）= 6组
- **中性化**：行业（申万一级）+ 流通市值 OLS 回归取残差

## 目录结构

```
gtja191/
├── config/settings.py              # 全局配置（路径、DolphinDB连接、参数）
├── data/
│   ├── raw/                        # 原始数据（parquet/csv，不入git）
│   └── processed/                  # 预处理后面板（npz，不入git）
├── src/
│   ├── data/ddb_client.py          # DolphinDB数据访问层
│   ├── lib/
│   │   ├── ts_operators.py         # 时序算子（DELAY/DELTA/SUM/CORR/STD/TSRANK/SMA等）
│   │   ├── cross_section.py        # 截面算子（RANK/REGBETA/REGRESI/SEQUENCE）
│   │   └── special.py              # 特殊函数（DTM/DBM/SELF）
│   └── factors/
│       ├── alpha_001_050.py        # Alpha 1-50
│       ├── alpha_051_100.py        # Alpha 51-100
│       ├── alpha_101_150.py        # Alpha 101-150
│       └── alpha_151_191.py        # Alpha 151-191
├── scripts/
│   ├── step0_fetch_data.py         # 数据拉取（DolphinDB → parquet）
│   ├── step1_preprocess.py         # 预处理（复权、VWAP、过滤、面板构建）
│   ├── step2_compute_and_evaluate.py  # 因子计算 + 6组IC分析
│   ├── step3_neutralize_ic.py      # 行业+市值中性化IC分析
│   ├── step4_group_backtest.py     # 归档名单的五日五分组回测
│   └── step4_export_curves.py      # 从已有结果补导出逐期表和收益曲线
├── tests/                         # 基础函数、预处理和收益端点测试
├── output/                         # 结果输出（不入git）
├── gtja_alpha191_formula_audit.md  # 191因子公式审计
└── gtja_alpha191_implementation_plan.md  # 实现计划
```

## 执行流程

```bash
# 1. 拉取数据（需DolphinDB连接）
python scripts/step0_fetch_data.py

# 2. 预处理（复权、VWAP、股票池过滤、面板构建）
python scripts/step1_preprocess.py

# 3. 因子计算 + IC分析（3段×2周期：5日、10日）
python scripts/step2_compute_and_evaluate.py

# 4. 行业+市值中性化IC分析
python scripts/step3_neutralize_ic.py

# 5. 按五日归档的20因子名单运行五日持有回测，并导出收益图
python scripts/step4_group_backtest.py
```

## U盘迁移与结果保存

Step2/3的逐因子检查点、独立结果目录、文件占用处理与`--resume`续算见[结果保存说明](RESULT_SAVING.md)。

项目路径由 `config/settings.py` 自己所在的位置推导，不依赖固定盘符或终端当前目录。
将整个 `gtja191` 文件夹（含 `data/raw`、`data/processed`、行业映射文件）一起放在U盘。
E盘变成G盘后，无需修改配置。脚本会读取所在项目的 `data`，并把新结果写入同一项目的 `output`。

例如在另一台电脑的PowerShell中运行：

```powershell
Set-Location -LiteralPath 'G:\中山证券quant\gtja191'
python scripts/step2_compute_and_evaluate.py
python scripts/step3_neutralize_ic.py
```

也可以从任意目录，用脚本的完整路径启动；结果仍保存到U盘项目的 `output`。
可在项目目录运行以下命令，确认当前读取和写入的位置：

```powershell
python -c "from config.settings import PROJECT_ROOT, OUTPUT; print(PROJECT_ROOT); print(OUTPUT)"
```

新电脑需要安装Python和项目依赖；仅使用已有面板计算IC时不需要连接DolphinDB。
脚本需要写入的目录不存在时会自动创建。相同名称的结果文件会在下次运行时更新。

预处理与收益端点代码已修正。首次使用新代码时必须先运行Step1重建面板，再运行Step2/3/4。
旧面板缺少真实报价字段，计算脚本会报错并提示重建，不会回退使用填充价格。
已有输出仍是旧计算结果，只有重新运行后才会更新。

## 预处理与收益端点

- 在原始价格尺度上判断涨跌停，保留这些交易日的真实历史行情。
- OHLC乘复权因子，成交量除复权因子；成交金额保持现金额，VWAP按原始金额/成交量单位换算。
- 保留数据起始日以来的完整市场交易日历及暖启动历史；原始记录年龄只用于信号资格，不删除历史。
- `quote_open`、`quote_close`保存真实正成交量报价，缺失不填；`quote_valid`标记真实报价资格。
- 因子使用的OHLC最多向前填充配置的5个交易日，成交量、成交金额、VWAP和真实收益不前填。
- 五日、十日标签使用真实`t+1`开盘至`t+h`收盘，端点缺失时标签为NaN，拒绝用历史价格代替。
- IC在每个因子与收益共同有限的股票集合内分别排名，至少20只股票，并列取平均。
- 三个统计区间按信号日期划分；五日、十日标签可能跨越2020/2021分界，不应把该划分称作独立训练/测试检验。
- Step4采用独立的研究结算规则：信号日真实报价有效才可入选；持有期内停止更新，按持有期内最后有效收盘价估值并在期末假设结算。
  停更期间不参与下一周期选股，真实有效报价恢复后即可重新入选（无需价格数值变化）。买入端无报价时原权重留现金、收益0，不补位或追买。
  此规则只用于Step4，不回填因子输入或五日/十日IC真实端点；无法形成组合或应用结算规则后仍有缺失时，完整策略绩效仍不可评估。
  JSON、CSV记录研究结算口径、现金槽位与末价结算数量。规则细节见[Step4诊断说明](STEP4_DIAGNOSTICS.md)。
- Step4每个换仓日使用该因子全部合格、有限的股票，按信号排序后等人数分成Q1-Q5；所有股票恰好分入一组，组间人数最多差1只。
  并列因子按面板固定股票代码顺序稳定拆组。每组独立等权，正负因子均将预期较好信号放在Q5，多空为Q5−Q1。
  输出五组各自的完整绩效、净值、股票人数，以及多空绩效，不再计算独立的前50只组合。
- Step4的JSON还直接保存每个持有周期的五组收益率及信号/买入/结算日期。运行后导出逐期明细和每因子的五组与中证500对比图。
  连续持有指数与相同买卖窗口指数分图呈现，避免把周期间隔夜收益差异混入因子解释。
- 当前Step4固定持有5个交易日，每5个交易日换仓，买卖端点为`t+1`开盘至`t+5`收盘。
  五组及多空绩效均使用这一周期，单调性要求Q1至Q5年化收益严格递增；未扣交易成本，回撤仍按各持有周期末净值计算。

重建顺序：

```powershell
python scripts/step1_preprocess.py
python scripts/step2_compute_and_evaluate.py
python scripts/step3_neutralize_ic.py
# 如需分组回测，再运行：
python scripts/step4_group_backtest.py
```

Step1需要已有的 `stock_daily.parquet`、`index_500.parquet` 和 `trade_dates.csv`。
若股票原始文件自带 `circ_mv` 列，直接使用；否则可从独立 `circ_mv.parquet` 合并。
两者都没有时流通市值保持缺失，中性化分析需要补齐该数据。

## IC分析设计

Step4缺失原因、负向因子多空/回撤修正，以及Alpha190确认缺陷的处理见[Step4诊断说明](STEP4_DIAGNOSTICS.md)。

基础算子的NaN/Inf、完整窗口、SMA恢复、条件三态与显式条件回归规则见
[算子缺失值契约](OPERATOR_MISSING_VALUES.md)。
这些规则已在算子层统一；因子内部直接比较和显式补零仍需逐项复核。

### 时间段
| 段 | 区间 | 说明 |
|---|---|---|
| 2015-2020 | 2015.02 ~ 2020.12 | 历史样本 |
| 2021-2026 | 2021.01 ~ 2026.08 | 近年样本 |
| full | 2015.02 ~ 2026.08 | 全期 |

当前Step4已切回五日归档的20因子名单及方向；这组固定名单的原始筛选记录不完整。
此前按历史十日IC正十负十筛选并运行的十日研究保留在归档中，选择快照仍为`config/backtest_selection_h10.json`。
当前五日名单不匹配十日快照时，结果元数据明确记录为固定列表。
当前回测包含2026年，并不是仅2021-2025；此处也没有将历史筛选区间改为2016年起。
上述IC区间只按信号日描述划分，历史段末端的五日/十日收益可能跨入2021；当前流程不应称作严格样本外筛选。
若研究目标另定2016-2020筛选、2021-2025验证，需要明确重设日期、筛选规则并限制历史标签退出日期不超过2020末。

此前2021—2026年的五日持有回测已完整归档在
`output/archive/backtest_2021-2026_h5_20261022_6ad47e04/`，保留原JSON、汇总、逐期表与图集。
项目`output`下同名当前结果已恢复为上述五日结果。十日结果归档于`output/archive/backtest_2021-2026_h10_20261022_2fd4ab77/`。
六个严格单调因子的相关性报告见`output/factor_correlation_h5_six/index.html`。

### 周期收益与基准图

绘图环境首次安装：

```powershell
python -m pip install -r requirements-plot.txt
```

正常运行Step4会同时记录和导出周期收益、累计收益曲线。对已有回测结果补图，不需要重新计算因子：

```powershell
python scripts/step4_export_curves.py
```

默认读取本项目现有回测JSON、面板日期和原始中证500行情，并写入本项目output目录；盘符变化无需改代码。
补图脚本从保存结果识别持有与换仓周期，兼容已归档的五日结果和新的十日结果，不会把旧五日收益按十日重新解释。
逐期宽表、按因子/组/期排列的长表、曲线数据、导出元信息，以及backtest_curves/index.html离线图集一并保存。
宽表增加long_short_return（本期Q5收益减Q1收益，不额外除以2）和long_short_nav（逐期1＋多空收益的复利净值）；曲线数据也包含long_short_nav，长表仍只记录五个股票组。
每张中文图包含Q1-Q5、中证500及Q5−Q1多空，共七条曲线。曲线按期复利累计，不将各期收益简单相加；起点为0%累计收益，日期使用每期结算日，沿用研究结算规则且未扣交易费用。

### 收益周期
- h=5：t+1开盘至t+5收盘收益
- h=10：t+1开盘至t+10收盘收益
- 统一由 `config/settings.py` 的 `PREDICTION_HORIZONS = (5, 10)` 控制。
- 这里的5日、10日是IC标签周期；Step4当前固定5日持有与5日换仓，IC仍保留两个周期。
- 保留 `factor_summary_3x3.csv`、`ic_results_3x3.json` 历史文件名以兼容读取；新内容实际为3段×2周期，不含两日IC。

### IC统计量
- IC均值、IC标准差、ICIR、t值、胜率、样本数

### 中性化
- **行业**：申万一级行业（31类），哑变量回归
- **市值**：log(流通市值)
- **方法**：每日截面 OLS 回归，`factor ~ industry_dummies + log(circ_mv) + 1`，取残差

## 环境配置

可选的CUDA因子/IC计算、安装与对照验证见[CUDA运行说明](CUDA.md)。原命令仍使用CPU；加`--backend cuda`启用GPU。

本项目的VS Code新终端默认使用 `GTJA191 (tslib)` 配置，启动时自动加载Conda并激活 `tslib`。
现有终端不会随设置修改而重新激活，需要关闭后新建。
该配置仅为当前终端设置 `RemoteSigned`，允许本地脚本运行，不修改系统或用户的持久执行策略。
普通PowerShell中可在项目目录手动加载同一入口：

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
. .\scripts\activate_tslib.ps1
python -c "import sys; print(sys.executable)"
```

入口根据脚本位置定位项目，E/G盘符变化无需改脚本；Conda按本机环境变量、PATH及用户默认安装目录查找。
若Conda装在自定义目录，可传入 `-CondaExecutable 'D:\Miniconda3\Scripts\conda.exe'`。
另一台电脑仍需安装Conda并准备名为 `tslib` 的环境；U盘项目本身不包含这套本机Python环境。
`conda activate` 在普通新PowerShell中不可识别时，可用本机Conda完整路径执行一次 `conda init powershell`，然后重开终端。
Windows PowerShell默认禁止脚本时，初始化profile也会被拦截；上面的两行命令可在当前终端直接完成激活。

```bash
# DolphinDB连接（环境变量）
set DDB_PASSWORD=your_password

# Python依赖
pip install numpy pandas dolphindb
```

## 文档

- `gtja_alpha191_formula_audit.md` — 191因子公式完备性审计（A/B/C/D分类）
- `gtja_alpha191_implementation_plan.md` — 实现计划与函数语义说明
