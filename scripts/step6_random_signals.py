# coding=utf-8
"""
Step7: 随机分位对照信号生成

每个换仓日从全市场有效股票中随机抽500只，与alpha95 Top500同频率、同数量、同等权。
用于验证因子选股是否有真实贡献，还是随便选500只小盘股都能赚。

输出到 output/goldminer_random/signals/，格式与单因子一致。
"""
import sys, os, json, csv, hashlib
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
from config.settings import DATA_PROCESSED, OUTPUT

HOLDING_DAYS = 5
TOP_N = 500
BACKTEST_START = "2021-01-01"
BACKTEST_END = "2026-08-31"
SEED = 42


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
    print("=" * 70)
    print("Step7: 随机分位对照信号生成")
    print("=" * 70)

    panel = np.load(DATA_PROCESSED / "panel.npz")
    dates = np.load(DATA_PROCESSED / "dates.npy", allow_pickle=True)
    stocks = np.load(DATA_PROCESSED / "stocks.npy", allow_pickle=True)
    T, N = panel["close"].shape
    print(f"  T={T}, N={N}")

    close = panel["close"]
    vol = panel["vol"]

    date_arr = pd.to_datetime(dates)
    bt_mask = (date_arr >= pd.Timestamp(BACKTEST_START)) & (date_arr <= pd.Timestamp(BACKTEST_END))
    bt_indices = np.where(bt_mask)[0]
    print(f"  回测区间: {dates[bt_indices[0]]} ~ {dates[bt_indices[-1]]} ({len(bt_indices)}天)")

    rebalance_indices = list(range(bt_indices[0], bt_indices[-1] - HOLDING_DAYS + 1, HOLDING_DAYS))
    print(f"  换仓次数: {len(rebalance_indices)}")

    # 每个换仓日的有效股票：vol>0 且非NaN
    rng = np.random.default_rng(SEED)

    schedules = []
    targets = []
    period_id = 0

    for t in rebalance_indices:
        t1 = t + 1
        t5 = t + HOLDING_DAYS
        if t5 >= T:
            break

        # 有效股票：当天有成交量，排除北交所（掘金无数据权限）
        non_bj = np.array([not str(s).endswith('.BJ') and str(s) != '302132.SZ' for s in stocks])
        valid = (vol[t] > 0) & (~np.isnan(close[t])) & non_bj
        valid_idx = np.where(valid)[0]
        if len(valid_idx) < TOP_N:
            continue

        # 随机抽500只
        selected = rng.choice(valid_idx, size=TOP_N, replace=False)

        period_id += 1
        signal_date = str(dates[t])[:10]
        entry_date = str(dates[t1])[:10]
        exit_order_date = str(dates[t5])[:10]
        exit_date = str(dates[t5 + 1])[:10] if t5 + 1 < T else str(dates[-1])[:10]

        schedules.append({
            'period_id': period_id,
            'signal_date': signal_date,
            'entry_date': entry_date,
            'exit_order_date': exit_order_date,
            'exit_date': exit_date,
            'target_count': len(selected),
        })

        weight = 1.0 / len(selected)
        for j in selected:
            local_sym = str(stocks[j])
            gm_sym = map_symbol(local_sym)
            targets.append({
                'period_id': period_id,
                'signal_date': signal_date,
                'entry_date': entry_date,
                'exit_date': exit_date,
                'local_symbol': local_sym,
                'symbol': gm_sym,
                'factor_value': 0.0,
                'weight': weight,
            })

    print(f"\n  共 {period_id} 期信号")

    out_dir = OUTPUT / "goldminer_random" / "signals"
    out_dir.mkdir(parents=True, exist_ok=True)

    calendar = [{'date': str(dates[i])[:10]} for i in range(rebalance_indices[0], rebalance_indices[-1] + HOLDING_DAYS + 2) if i < T]

    schedule_fields = ['period_id', 'signal_date', 'entry_date', 'exit_order_date', 'exit_date', 'target_count']
    target_fields = ['period_id', 'signal_date', 'entry_date', 'exit_date', 'local_symbol', 'symbol', 'factor_value', 'weight']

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

    manifest = {
        'schema_version': 1,
        'created_at_utc': pd.Timestamp.now(tz='UTC').isoformat(),
        'factor': 'random_control',
        'holding_period_days': HOLDING_DAYS,
        'rebalance_days': HOLDING_DAYS,
        'top_n': TOP_N,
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
        'seed': SEED,
        'rules': {
            'selection': '每个换仓日从有效股票中随机抽500只，不按因子排序',
            'weights': '1/500等权',
            'purpose': '对照实验：如果随机500只也能跑赢基准，说明因子alpha不显著',
        },
        'files': {name: {'sha256': sha256_file(out_dir / name), 'rows': count}
                  for name, count in (('schedules.csv', len(schedules)),
                                      ('targets.csv', len(targets)),
                                      ('calendar.csv', len(calendar)))},
    }

    (out_dir / 'manifest.json').write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

    print(f"\n信号已保存: {out_dir}")
    print(f"  schedules.csv: {len(schedules)} 期")
    print(f"  targets.csv: {len(targets)} 条")
    print(f"  calendar.csv: {len(calendar)} 天")


if __name__ == "__main__":
    main()
