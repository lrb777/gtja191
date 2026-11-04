# coding=utf-8
"""
Step6: 多因子轮动信号生成

从全部可用因子中，每60个交易日（约3个月）根据可配置回看窗口的5日Rank IC选择最优因子，
该因子在接下来60天内主导选股（Top200），每5个交易日换仓。
剔除北交所后，每期按因子方向选前500只候选，回测取前200只目标。

信号输出到 output/goldminer_multifactor/signals/

首个轮动周期: 用2015-2020样本内5日IC选最优因子
后续周期: 用过去N个交易日（默认732，约3年）的5日Rank IC均值选最优因子
"""
import sys, os, time, warnings, json, hashlib, csv, argparse
from pathlib import Path
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
from config.settings import DATA_PROCESSED, OUTPUT

from src.factors.alpha_001_050 import *
from src.factors.alpha_051_100 import *
from src.factors.alpha_101_150 import *
from src.factors.alpha_151_191 import *


def get_all_alpha_funcs():
    """获取全部191个因子函数"""
    funcs = {}
    for name in sorted(globals().keys()):
        if name.startswith('alpha') and callable(globals()[name]):
            funcs[name] = globals()[name]
    return funcs


ROTOR_PERIOD = 60       # 约3个月
HOLDING_DAYS = 5
TOP_N = 200
CANDIDATE_N = 500       # 剔除北交所后选500只候选，target_count仍为TOP_N=200
BACKTEST_START = "2021-01-01"
BACKTEST_END = "2026-08-31"
IC_LOOKBACK = 732       # 约3年
IC_SAMPLE_STEP = 5      # IC采样间隔，加速计算


def compute_rank_ic(factor_row, ret_row):
    """单日截面Rank IC"""
    mask = ~(np.isnan(factor_row) | np.isnan(ret_row))
    nv = mask.sum()
    if nv < 20:
        return np.nan
    fv = factor_row[mask]
    rv = ret_row[mask]
    fr = fv.argsort().argsort().astype(np.float64)
    rr = rv.argsort().argsort().astype(np.float64)
    fr -= fr.mean()
    rr -= rr.mean()
    den = np.sqrt(np.dot(fr, fr) * np.dot(rr, rr))
    if den > 0:
        return np.dot(fr, rr) / den
    return np.nan


def select_top_n(factor_row, n, positive=True, eligible=None):
    """在eligible股票池中按因子方向选前n只"""
    valid = ~np.isnan(factor_row)
    if eligible is not None:
        valid &= eligible
    if valid.sum() < n:
        return None
    vals = factor_row[valid]
    valid_idx = np.where(valid)[0]
    if positive:
        idx_local = np.argpartition(vals, -n)[-n:]
    else:
        idx_local = np.argpartition(-vals, -n)[-n:]
    return valid_idx[idx_local]


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def map_symbol(local_symbol):
    import re
    match = re.fullmatch(r'([0-9]{6})\.(SH|SZ|BJ)', str(local_symbol))
    if match is None:
        raise ValueError(f'无法映射股票代码: {local_symbol}')
    exchange = {'SH': 'SHSE', 'SZ': 'SZSE', 'BJ': 'BJSE'}[match[2]]
    return f'{exchange}.{match[1]}'


def main():
    parser = argparse.ArgumentParser(description="多因子轮动信号生成")
    parser.add_argument("--lookback", type=int, default=IC_LOOKBACK,
                        help=f"IC回看窗口（交易日），默认{IC_LOOKBACK}（约2年）")
    parser.add_argument("--output-dir", type=str, default="",
                        help="信号输出目录，默认 output/goldminer_multifactor/signals")
    args = parser.parse_args()
    ic_lookback = args.lookback

    print("=" * 70)
    print(f"Step6: 多因子轮动信号生成（191因子，回看{ic_lookback}天）")
    print("=" * 70)

    # 加载面板
    print("\n加载面板数据...", flush=True)
    panel = np.load(DATA_PROCESSED / "panel.npz")
    dates = np.load(DATA_PROCESSED / "dates.npy", allow_pickle=True)
    stocks = np.load(DATA_PROCESSED / "stocks.npy", allow_pickle=True).astype(str)
    eligible = np.array([not symbol.endswith(".BJ") for symbol in stocks], dtype=bool)
    T, N = panel["close"].shape
    print(f"  T={T}, N={N}，剔除北交所后可用股票={int(eligible.sum())}", flush=True)

    close = panel["close"]
    open_ = panel["open"]
    data = {k: panel[k] for k in panel.files}

    # 5日前瞻收益（t+1开盘 -> t+5收盘）
    fwd_ret = np.full_like(close, np.nan)
    fwd_ret[:-HOLDING_DAYS] = close[HOLDING_DAYS:] / open_[1:-HOLDING_DAYS + 1] - 1

    # 回测区间
    date_arr = pd.to_datetime(dates)
    bt_mask = (date_arr >= pd.Timestamp(BACKTEST_START)) & (date_arr <= pd.Timestamp(BACKTEST_END))
    bt_indices = np.where(bt_mask)[0]
    print(f"  回测区间: {dates[bt_indices[0]]} ~ {dates[bt_indices[-1]]} ({len(bt_indices)}天)", flush=True)

    # 换仓日索引
    rebalance_indices = list(range(bt_indices[0], bt_indices[-1] - HOLDING_DAYS + 1, HOLDING_DAYS))
    print(f"  换仓次数: {len(rebalance_indices)}", flush=True)

    # 轮动周期边界
    rotor_boundaries = rebalance_indices[::ROTOR_PERIOD // HOLDING_DAYS]
    rotor_boundaries_set = set(rotor_boundaries)
    print(f"  轮动周期数: {len(rotor_boundaries)}", flush=True)

    # 加载预计算的因子值（分文件存储）
    factor_dir = DATA_PROCESSED / "factor_all"
    if not factor_dir.exists():
        print(f"\n错误: {factor_dir} 不存在，请先运行 scripts/step5_precompute_factors.py", flush=True)
        return
    print("\n加载预计算因子值...", flush=True)
    factor_files = list(factor_dir.glob("*.npy"))
    available_factors = [f.stem for f in factor_files]
    print(f"  可用因子: {len(available_factors)} 个", flush=True)

    all_funcs = get_all_alpha_funcs()
    # 只保留有预计算值的因子
    all_funcs = {k: v for k, v in all_funcs.items() if k in available_factors}
    print(f"  因子池: {len(all_funcs)} 个", flush=True)

    # 读取预计算的每日IC
    import json
    daily_ic_path = factor_dir / "daily_ic.npy"
    ic_columns_path = factor_dir / "daily_ic_columns.json"
    sample_ic_path = factor_dir / "sample_ic.json"

    if daily_ic_path.exists() and ic_columns_path.exists() and sample_ic_path.exists():
        print("加载预计算的每日IC...", flush=True)
        daily_ic = np.load(daily_ic_path)  # (T, n_factors)
        with open(ic_columns_path, 'r') as f:
            ic_columns = json.load(f)
        with open(sample_ic_path, 'r') as f:
            ic_results = json.load(f)
        ic_col_idx = {name: i for i, name in enumerate(ic_columns)}
        factor_directions = {k: v > 0 for k, v in ic_results.items()}
        print(f"  每日IC矩阵: {daily_ic.shape}", flush=True)
        print(f"  因子方向来源: sample_ic.json（仅用于多空方向，选因子用滚动窗口）", flush=True)
    else:
        print("\n错误: 缺少预计算的IC文件，请先运行 step5_precompute_factors.py", flush=True)
        return

    # 生成信号
    print("\n生成多因子轮动信号...", flush=True)
    current_factor = None
    cached_factor_name = None
    current_factor_values = None
    rotor_log = []
    schedules = []
    targets = []
    period_id = 0

    for i, t in enumerate(rebalance_indices):
        t1 = t + 1
        t5 = t + HOLDING_DAYS
        if t5 >= T:
            break

        # 轮动周期边界：从预计算的每日IC选最优因子（首个周期也走同一窗口逻辑）
        if t in rotor_boundaries_set:
            ic_window_start = max(0, t - ic_lookback)
            # 直接从daily_ic取窗口均值
            ic_window = daily_ic[ic_window_start:t]  # (window_days, n_factors)
            ic_means = np.nanmean(ic_window, axis=0)  # (n_factors,)
            best_idx = np.nanargmax(np.abs(ic_means))
            best_name = ic_columns[best_idx]
            best_abs_ic = ic_means[best_idx]

            if i == 0:
                print(f"  {dates[t]}: 首期选因子 {best_name} (IC={best_abs_ic:+.4f})", flush=True)
            elif best_name != current_factor:
                print(f"  {dates[t]}: 切换 {current_factor} -> {best_name} (IC={best_abs_ic:+.4f})", flush=True)
            else:
                print(f"  {dates[t]}: 保持 {best_name} (IC={best_abs_ic:+.4f})", flush=True)

            current_factor = best_name
            rotor_log.append({'signal_date': str(dates[t])[:10], 'selected_factor': current_factor, 'selected_ic': round(float(best_abs_ic), 4)})

        # 获取当前因子值（只在因子切换时加载）
        if cached_factor_name != current_factor:
            current_factor_values = np.load(factor_dir / f"{current_factor}.npy")
            cached_factor_name = current_factor

        positive = factor_directions[current_factor]
        factor_row = current_factor_values[t]
        selected = select_top_n(factor_row, CANDIDATE_N, positive=positive, eligible=eligible)
        if selected is None:
            continue

        if positive:
            selected = selected[np.argsort(-factor_row[selected])]
        else:
            selected = selected[np.argsort(factor_row[selected])]

        period_id += 1
        signal_date = str(dates[t])[:10]
        entry_date = str(dates[t1])[:10]
        exit_order_date = str(dates[t5])[:10]
        exit_date = str(dates[t5 + 1])[:10] if t5 + 1 < T else str(dates[-1])[:10]

        schedules.append({'period_id': period_id, 'signal_date': signal_date, 'entry_date': entry_date,
                          'exit_order_date': exit_order_date, 'exit_date': exit_date,
                          'target_count': TOP_N, 'candidate_count': len(selected), 'factor': current_factor})

        weight = 1.0 / TOP_N
        for rank, j in enumerate(selected):
            local_sym = str(stocks[j])
            gm_sym = map_symbol(local_sym)
            targets.append({'period_id': period_id, 'signal_date': signal_date, 'entry_date': entry_date,
                            'exit_date': exit_date, 'local_symbol': local_sym, 'symbol': gm_sym,
                            'factor': current_factor, 'factor_value': float(factor_row[j]),
                            'rank': rank + 1, 'weight': weight})

    print(f"\n  共 {period_id} 期信号", flush=True)

    # 输出目录
    if args.output_dir:
        out_dir = Path(args.output_dir)
    else:
        out_dir = OUTPUT / "goldminer_multifactor" / "signals"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 日历
    calendar = [{'date': str(dates[i])[:10]} for i in range(rebalance_indices[0], rebalance_indices[-1] + HOLDING_DAYS + 2) if i < T]

    # 写CSV
    schedule_fields = ['period_id', 'signal_date', 'entry_date', 'exit_order_date', 'exit_date', 'target_count', 'candidate_count', 'factor']
    target_fields = ['period_id', 'signal_date', 'entry_date', 'exit_date', 'local_symbol', 'symbol', 'factor', 'factor_value', 'rank', 'weight']

    for path, fields, rows in [
        (out_dir / 'schedules.csv', schedule_fields, schedules),
        (out_dir / 'targets.csv', target_fields, targets),
        (out_dir / 'calendar.csv', ['date'], calendar),
    ]:
        tmp = path.with_name(path.name + '.tmp')
        with tmp.open('w', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        tmp.replace(path)

    # manifest
    factor_usage = {}
    for s in schedules:
        factor_usage[s['factor']] = factor_usage.get(s['factor'], 0) + 1

    manifest = {
        'schema_version': 1,
        'created_at_utc': pd.Timestamp.now(tz='UTC').isoformat(),
        'factor': 'multifactor_rotor',
        'universe': '沪深A股（剔除北交所）',
        'exclude_exchanges': ['BJSE'],
        'factor_pool_size': len(all_funcs),
        'rotor_period_days': ROTOR_PERIOD,
        'ic_lookback_days': ic_lookback,
        'ic_sample_step': IC_SAMPLE_STEP,
        'ic_metric': '5日Rank IC均值',
        'first_factor': rotor_log[0]['selected_factor'],
        'holding_period_days': HOLDING_DAYS,
        'rebalance_days': HOLDING_DAYS,
        'top_n': TOP_N,
        'candidate_n': CANDIDATE_N,
        'frequency': '1d',
        'execution': 'next_open_to_close',
        'requested_start_date': BACKTEST_START,
        'requested_end_date': BACKTEST_END,
        'first_signal_date': schedules[0]['signal_date'],
        'first_entry_date': schedules[0]['entry_date'],
        'last_signal_date': schedules[-1]['signal_date'],
        'last_exit_date': schedules[-1]['exit_date'],
        'period_count': len(schedules),
        'target_row_count': len(targets),
        'calendar_row_count': len(calendar),
        'unique_target_symbols': len(set(t['symbol'] for t in targets)),
        'factor_usage': factor_usage,
        'rotor_log': rotor_log,
        'rules': {
            'selection': f'每{ROTOR_PERIOD}个交易日，在剔除北交所后的沪深A股中选过去{ic_lookback}天|IC|最大的因子',
            'direction': '正IC买高，负IC买低',
            'candidates': f'剔除北交所后，每期按因子值选前{CANDIDATE_N}只候选，回测取前{TOP_N}只目标',
            'weights': f'每只权重1/{TOP_N}',
            'calendar': '信号t，t+1开盘买；t+5收盘后调仓；每5市场日一条信号',
            'first_period': '用2015-2020样本内5日IC选首个因子',
        },
        'files': {name: {'sha256': sha256_file(out_dir / name), 'rows': count}
                  for name, count in (('schedules.csv', len(schedules)),
                                      ('targets.csv', len(targets)),
                                      ('calendar.csv', len(calendar)))},
    }

    (out_dir / 'manifest.json').write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

    # 打印轮动日志
    print("\n" + "=" * 70)
    print("=== 轮动日志 ===")
    print("=" * 70)
    print(f"{'日期':>12s} | {'选中因子':>10s} | {'IC':>8s}")
    print('-' * 40)
    for entry in rotor_log:
        print(f"{entry['signal_date']:>12s} | {entry['selected_factor']:>10s} | {entry['selected_ic']:>+8.4f}")

    print(f"\n因子使用次数:")
    for f, c in sorted(factor_usage.items(), key=lambda x: -x[1]):
        print(f"  {f}: {c}期 ({c/len(schedules)*100:.1f}%)")

    print(f"\n信号已保存: {out_dir}")
    print(f"  schedules.csv: {len(schedules)} 期")
    print(f"  targets.csv: {len(targets)} 条")
    print(f"  calendar.csv: {len(calendar)} 天")
    print(f"  manifest.json: 元数据")

    print("\n" + "=" * 70)
    print("信号生成完成，请运行回测：")
    print("=" * 70)
    print("请配置 GM_TOKEN 与 GM_STRATEGY_ID 环境变量，或使用掘金终端凭据。")
    print(f"将 backtests/goldminer/main.py 的 SIGNALS_DIR 设为：{out_dir}")
    print("python backtests/goldminer/main.py")


if __name__ == "__main__":
    main()
