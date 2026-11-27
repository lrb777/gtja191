# coding=utf-8
"""Generate small-cap signals from circulating market cap.

Signal rule: on each rebalance date, use ``-log(circ_mv)`` as the factor and
select the 200 smallest eligible HS stocks.  The optional bottom-20% pool is
recorded in the manifest; with a pool larger than 200 the result is the 200
smallest stocks.  Execution follows the existing Goldminer framework.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from config.settings import DATA_PROCESSED, DATA_RAW, OUTPUT
from step6_multifactor_rotation_signals import (
    HOLDING_DAYS, BACKTEST_START, BACKTEST_END, sha256_file, map_symbol,
    load_flags, signal_tradable, write_csv,
)

TOP_N = 200
BOTTOM_QUANTILE = 0.2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default=BACKTEST_START)
    parser.add_argument("--end", default=BACKTEST_END)
    parser.add_argument("--top-n", type=int, default=TOP_N)
    parser.add_argument("--bottom-quantile", type=float, default=BOTTOM_QUANTILE)
    parser.add_argument("--flags-path", type=Path,
                        default=Path(DATA_RAW) / "stock_flags.parquet")
    parser.add_argument("--output-dir", type=Path,
                        default=Path(OUTPUT) / "goldminer_multifactor" /
                        "signals_small_cap_circmv_top200")
    args = parser.parse_args()

    if args.top_n < 1 or not 0 < args.bottom_quantile <= 1:
        parser.error("invalid top_n or bottom_quantile")
    if not args.flags_path.is_file():
        raise FileNotFoundError(f"缺少 stock_flags: {args.flags_path}")
    if args.output_dir.exists():
        raise SystemExit(f"输出目录已存在: {args.output_dir}")

    dates = np.load(Path(DATA_PROCESSED) / "dates.npy", allow_pickle=True)
    stocks = np.load(Path(DATA_PROCESSED) / "stocks.npy", allow_pickle=True).astype(str)
    with np.load(Path(DATA_PROCESSED) / "panel.npz") as panel:
        circ_mv = panel["circ_mv"]
        eligible = panel["quote_valid"] & panel["ipo_eligible"]
    date_index = pd.DatetimeIndex(pd.to_datetime(dates))
    bt_mask = (date_index >= pd.Timestamp(args.start)) & (date_index <= pd.Timestamp(args.end))
    bt_indices = np.flatnonzero(bt_mask)
    if not len(bt_indices):
        raise ValueError("回测区间没有交易日")
    rebalance_indices = []
    for t in range(bt_indices[0], bt_indices[-1] + 1, HOLDING_DAYS):
        if t + HOLDING_DAYS + 1 > bt_indices[-1]:
            break
        rebalance_indices.append(t)
    if not rebalance_indices:
        raise ValueError("回测区间不足一个完整持有周期")

    signal_dates = {str(dates[t])[:10] for t in rebalance_indices}
    entry_dates = {str(dates[t + 1])[:10] for t in rebalance_indices}
    exit_order_dates = {str(dates[t + HOLDING_DAYS])[:10] for t in rebalance_indices}
    flags, flags_by_date = load_flags(
        args.flags_path, signal_dates | entry_dates | exit_order_dates
    )

    schedules = []
    targets = []
    pool_sizes = []
    period_id = 0
    for t in rebalance_indices:
        signal_date = str(dates[t])[:10]
        entry_date = str(dates[t + 1])[:10]
        exit_order_date = str(dates[t + HOLDING_DAYS])[:10]
        exit_date = str(dates[t + HOLDING_DAYS + 1])[:10]
        tradable = signal_tradable(flags_by_date, signal_date)
        if not tradable:
            print(f"{signal_date}: signal flags unavailable, skip", flush=True)
            continue
        base = (eligible[t] & np.isin(stocks, list(tradable))
                & np.isfinite(circ_mv[t]) & (circ_mv[t] > 0))
        idx = np.flatnonzero(base)
        if len(idx) < args.top_n:
            print(f"{signal_date}: eligible stocks {len(idx)} < {args.top_n}", flush=True)
            continue
        cutoff = float(np.quantile(circ_mv[t][idx], args.bottom_quantile))
        pool = idx[circ_mv[t][idx] <= cutoff]
        if len(pool) < args.top_n:
            pool = idx
        order = pool[np.argsort(circ_mv[t][pool], kind="stable")[:args.top_n]]
        if len(order) < args.top_n:
            print(f"{signal_date}: selected {len(order)} < {args.top_n}", flush=True)
            continue
        pool_sizes.append(len(pool))
        period_id += 1
        schedules.append({
            "period_id": period_id, "signal_date": signal_date,
            "entry_date": entry_date, "exit_order_date": exit_order_date,
            "exit_date": exit_date, "target_count": len(order),
            "factor": "small_cap_circ_mv",
        })
        for rank, j in enumerate(order, start=1):
            targets.append({
                "period_id": period_id, "signal_date": signal_date,
                "entry_date": entry_date, "exit_date": exit_date,
                "local_symbol": stocks[j], "symbol": map_symbol(stocks[j]),
                "factor": "small_cap_circ_mv",
                "factor_value": -float(np.log(circ_mv[t, j])),
                "rank": rank, "weight": 1.0 / len(order),
            })

    if not schedules or not targets:
        raise RuntimeError("没有生成小市值信号")

    args.output_dir.mkdir(parents=True, exist_ok=False)
    schedule_fields = ["period_id", "signal_date", "entry_date",
                       "exit_order_date", "exit_date", "target_count", "factor"]
    target_fields = ["period_id", "signal_date", "entry_date", "exit_date",
                     "local_symbol", "symbol", "factor", "factor_value",
                     "rank", "weight"]
    write_csv(args.output_dir / "schedules.csv", schedules, schedule_fields)
    write_csv(args.output_dir / "targets.csv", targets, target_fields)

    calendar = []
    last_index = rebalance_indices[-1] + HOLDING_DAYS + 1
    for i in range(rebalance_indices[0], last_index + 1):
        if i < len(dates):
            calendar.append({"date": str(dates[i])[:10]})
    write_csv(args.output_dir / "calendar.csv", calendar, ["date"])

    flag_columns = ["date", "symbol", "is_suspended", "is_st",
                    "limit_status", "is_open_limit", "listed_trading_days"]
    flag_source = flags[["trade_date", "ts_code", "is_suspended", "is_st",
                         "limit_status", "is_open_limit", "listed_trading_days"]]
    entry_keys = pd.DataFrame([
        {"date": row["entry_date"], "symbol": row["symbol"],
         "local_symbol": row["local_symbol"]}
        for row in targets
    ])
    symbol_map = {row["local_symbol"]: row["symbol"] for row in targets}
    exit_dates = sorted({row["exit_order_date"] for row in schedules})
    exit_symbols = sorted(symbol_map)
    exit_keys = pd.DataFrame([
        {"date": day, "symbol": symbol_map[local_symbol], "local_symbol": local_symbol}
        for day in exit_dates
        for local_symbol in exit_symbols
    ])
    flag_counts = {}
    for phase, keys in (("entry", entry_keys), ("exit", exit_keys)):
        merged = keys.merge(flag_source, left_on=["date", "local_symbol"],
                            right_on=["trade_date", "ts_code"], how="left")
        merged["is_suspended"] = merged["is_suspended"].fillna(1).astype(int)
        merged["is_st"] = merged["is_st"].fillna(1).astype(int)
        merged["is_open_limit"] = merged["is_open_limit"].fillna(1).astype(int)
        merged["limit_status"] = merged["limit_status"].fillna(9).astype(int)
        merged["listed_trading_days"] = merged["listed_trading_days"].fillna(-1).astype(int)
        write_csv(args.output_dir / f"{phase}_flags.csv",
                  merged[flag_columns].to_dict("records"), flag_columns)
        flag_counts[phase] = len(merged)

    manifest = {
        "schema_version": 1,
        "created_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "factor": "small_cap_circ_mv",
        "factor_representation": "raw_circ_mv",
        "factor_transform": "-log(circ_mv)",
        "direction": 1,
        "universe": "沪深A股（剔除北交所）",
        "exclude_exchanges": ["BJSE"],
        "bottom_quantile": args.bottom_quantile,
        "pool_size": {
            "min": min(pool_sizes), "median": float(np.median(pool_sizes)),
            "max": max(pool_sizes),
        },
        "holding_period_days": HOLDING_DAYS,
        "rebalance_days": HOLDING_DAYS,
        "top_n": args.top_n,
        "frequency": "1d",
        "execution": "next_open_to_exit_order_close",
        "requested_start_date": args.start,
        "requested_end_date": args.end,
        "first_signal_date": schedules[0]["signal_date"],
        "first_entry_date": schedules[0]["entry_date"],
        "last_signal_date": schedules[-1]["signal_date"],
        "last_exit_date": schedules[-1]["exit_date"],
        "period_count": len(schedules),
        "target_row_count": len(targets),
        "calendar_row_count": len(calendar),
        "unique_target_symbols": len(set(row["symbol"] for row in targets)),
        "rules": {
            "selection": "信号日流通市值取负对数，末20%池内取市值最小的200只",
            "direction": "负对数市值越大越优",
            "neutralization": "不中性化；小市值因子本身不应被市值中性化",
            "signal_filter": "信号日剔除ST、停牌、收盘涨/跌停、无flags",
            "entry_execution": "入场日剔除ST、停牌、开盘涨/跌停",
            "exit_execution": "卖出执行日停牌/跌停不卖，保留残仓",
            "weights": f"每只目标权重1/{args.top_n}",
        },
        "flags": {
            "entry": {"file": "entry_flags.csv", "rows": flag_counts["entry"],
                      "sha256": sha256_file(args.output_dir / "entry_flags.csv")},
            "exit": {"file": "exit_flags.csv", "rows": flag_counts["exit"],
                     "symbols": len(exit_symbols), "dates": len(exit_dates),
                     "sha256": sha256_file(args.output_dir / "exit_flags.csv")},
        },
        "files": {
            "schedules.csv": {"sha256": sha256_file(args.output_dir / "schedules.csv"),
                              "rows": len(schedules)},
            "targets.csv": {"sha256": sha256_file(args.output_dir / "targets.csv"),
                            "rows": len(targets)},
            "calendar.csv": {"sha256": sha256_file(args.output_dir / "calendar.csv"),
                             "rows": len(calendar)},
        },
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"信号已保存: {args.output_dir}", flush=True)
    print(f"schedules={len(schedules)}, targets={len(targets)}, calendar={len(calendar)}", flush=True)
    print(f"entry_flags={flag_counts['entry']}, exit_flags={flag_counts['exit']}", flush=True)


if __name__ == "__main__":
    main()
