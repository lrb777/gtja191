# coding=utf-8
"""Raw-factor multi-factor rotation with rolling 0.7 correlation filter.

The factor values and IC are raw (no industry/size neutralization).  Every
60 trading days the top five factors by trailing 5-day Rank IC are selected;
a greedy correlation filter keeps factors whose absolute average daily
cross-sectional Spearman correlation with already selected factors is < 0.7.
The target is 400 equal-weight stocks and execution follows the existing
Goldminer framework.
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
from src.data.panel_utils import daily_rank_ic
from src.data.raw_cache import RawFactorCache
from step6_multifactor_rotation_signals import (
    HOLDING_DAYS, BACKTEST_START, BACKTEST_END, sha256_file, map_symbol,
    load_flags, signal_tradable, write_csv,
)

TOP_N = 400
CANDIDATE_N = 500
N_FACTORS = 5
ROTATION_DAYS = 60
IC_LOOKBACK = 732
IC_LAG = 5
CORR_LOOKBACK = 732
CORR_THRESHOLD = 0.7
MIN_CORR_DAYS = 20
EXCLUDED_FACTORS = {"alpha30", "alpha138"}


def load_raw_cache():
    root = Path(DATA_PROCESSED) / "factor_raw"
    pointer = json.loads((root / "latest.json").read_text(encoding="utf-8"))
    fingerprint = pointer.get("fingerprint")
    if not isinstance(fingerprint, str):
        raise ValueError("factor_raw/latest.json 缺少 fingerprint")
    manifest = json.loads((root / fingerprint / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("complete") is not True:
        raise ValueError("原始因子缓存未完成")
    cache = RawFactorCache(
        DATA_PROCESSED, manifest["metadata"], manifest["shape"],
        manifest["horizons"], _readonly=True,
    )
    return cache


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default=BACKTEST_START)
    parser.add_argument("--end", default=BACKTEST_END)
    parser.add_argument("--top-n", type=int, default=TOP_N)
    parser.add_argument("--candidate-n", type=int, default=CANDIDATE_N)
    parser.add_argument("--n-factors", type=int, default=N_FACTORS)
    parser.add_argument("--rotation-days", type=int, default=ROTATION_DAYS)
    parser.add_argument("--ic-lookback", type=int, default=IC_LOOKBACK)
    parser.add_argument("--ic-lag", type=int, default=IC_LAG)
    parser.add_argument("--corr-lookback", type=int, default=CORR_LOOKBACK)
    parser.add_argument("--max-correlation", type=float, default=CORR_THRESHOLD)
    parser.add_argument("--flags-path", type=Path,
                        default=Path(DATA_RAW) / "stock_flags.parquet")
    parser.add_argument("--output-dir", type=Path,
                        default=Path(OUTPUT) / "goldminer_multifactor" /
                        "signals_multifactor_rotation_raw_corr070_top400")
    args = parser.parse_args()
    if (args.top_n < 1 or args.candidate_n < args.top_n or args.n_factors < 1
            or args.rotation_days <= 0 or args.ic_lookback <= 0
            or args.ic_lag < 0 or args.corr_lookback <= 0
            or not 0 <= args.max_correlation < 1):
        parser.error("invalid rotation/correlation/target parameters")
    if not args.flags_path.is_file():
        raise FileNotFoundError(f"缺少 stock_flags: {args.flags_path}")
    if args.output_dir.exists():
        raise SystemExit(f"输出目录已存在: {args.output_dir}")

    cache = load_raw_cache()
    dates = np.load(Path(DATA_PROCESSED) / "dates.npy", allow_pickle=True)
    stocks = np.load(Path(DATA_PROCESSED) / "stocks.npy", allow_pickle=True).astype(str)
    with np.load(Path(DATA_PROCESSED) / "panel.npz") as panel:
        eligible = panel["quote_valid"] & panel["ipo_eligible"]
    ic = np.load(cache.load_artifact("ic_h5.npy"))
    columns = json.loads(cache.load_artifact("daily_ic_columns.json").read_text(encoding="utf-8"))
    if ic.shape != (len(dates), len(columns)):
        raise ValueError("ic_h5 与日期/因子列形状不一致")
    allowed = [i for i, name in enumerate(columns) if name not in EXCLUDED_FACTORS]
    if len(allowed) < args.n_factors:
        raise ValueError("可用因子不足")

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
    rotor_step = max(1, args.rotation_days // HOLDING_DAYS)
    rotor_boundaries = set(rebalance_indices[::rotor_step])

    signal_dates = {str(dates[t])[:10] for t in rebalance_indices}
    entry_dates = {str(dates[t + 1])[:10] for t in rebalance_indices}
    exit_order_dates = {str(dates[t + HOLDING_DAYS])[:10] for t in rebalance_indices}
    flags, flags_by_date = load_flags(
        args.flags_path, signal_dates | entry_dates | exit_order_dates
    )

    factor_arrays = {}

    def factor_array(name):
        if name not in factor_arrays:
            factor_arrays[name] = cache.load_factor(name)
        return factor_arrays[name]

    def correlation(a, b, t):
        start = max(0, t - args.corr_lookback)
        end = max(start, t - HOLDING_DAYS)
        indices = np.arange(start, end, HOLDING_DAYS)
        if len(indices) < MIN_CORR_DAYS:
            return 1.0
        rho = daily_rank_ic(factor_array(a)[indices], factor_array(b)[indices])
        rho = np.abs(rho[np.isfinite(rho)])
        if len(rho) < MIN_CORR_DAYS:
            return 1.0
        return float(rho.mean())

    schedules = []
    targets = []
    rotor_log = []
    factor_usage = {}
    current = None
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
        tradable_mask = np.isin(stocks, list(tradable))

        if t in rotor_boundaries:
            ic_end = max(0, t - args.ic_lag)
            ic_start = max(0, ic_end - args.ic_lookback)
            window = ic[ic_start:ic_end][:, allowed]
            counts = np.isfinite(window).sum(axis=0)
            sums = np.nansum(window, axis=0)
            means = np.full(window.shape[1], np.nan, dtype=np.float64)
            usable = counts > 0
            means[usable] = sums[usable] / counts[usable]
            valid = (counts >= MIN_CORR_DAYS) & np.isfinite(means) & (means != 0)
            candidates = np.flatnonzero(valid)
            candidates = candidates[np.argsort(-np.abs(means[candidates]), kind="stable")]
            selected = []
            rejected_corr = 0
            for local in candidates:
                if len(selected) >= args.n_factors:
                    break
                name = columns[allowed[int(local)]]
                if any(correlation(name, old["factor"], t) >= args.max_correlation
                       for old in selected):
                    rejected_corr += 1
                    continue
                selected.append(dict(
                    factor=name, ic_mean=float(means[int(local)]),
                    direction=1 if means[int(local)] > 0 else -1,
                ))
            if not selected:
                print(f"{signal_date}: no factor passed correlation filter", flush=True)
                continue
            current = selected
            current_names = {row["factor"] for row in current}
            for name in list(factor_arrays):
                if name not in current_names:
                    del factor_arrays[name]
            rotor_log.append({
                "signal_date": signal_date,
                "factors": [row["factor"] for row in current],
                "ic_mean": [round(row["ic_mean"], 6) for row in current],
                "directions": [row["direction"] for row in current],
                "rejected_correlation": rejected_corr,
            })
            print(f"{signal_date}: {[row['factor'] for row in current]}", flush=True)
        if current is None:
            raise RuntimeError("first rotation boundary did not produce a factor set")

        base = eligible[t] & tradable_mask
        rows = []
        usable_factors = []
        for row in current:
            values = factor_array(row["factor"])[t]
            if (np.isfinite(values) & base).sum() < 20:
                continue
            rows.append(values)
            usable_factors.append(row)
        if not rows:
            print(f"{signal_date}: no finite raw factors", flush=True)
            continue
        common = base.copy()
        for values in rows:
            common &= np.isfinite(values)
        if common.sum() < args.top_n:
            print(f"{signal_date}: finite universe {int(common.sum())} < {args.top_n}", flush=True)
            continue
        composite = np.zeros(len(stocks), dtype=np.float64)
        used = 0
        for values, row in zip(rows, usable_factors):
            x = values[common] * row["direction"]
            std = float(np.std(x))
            if not np.isfinite(std) or std == 0:
                continue
            z = (x - float(np.mean(x))) / std
            tmp = np.zeros(len(stocks), dtype=np.float64)
            tmp[common] = z
            composite += tmp
            used += 1
        if not used:
            continue
        composite /= used
        valid_idx = np.flatnonzero(common)
        order = valid_idx[np.argsort(-composite[valid_idx], kind="stable")]
        selected_stocks = order[:args.candidate_n][:args.top_n]
        if len(selected_stocks) < args.top_n:
            print(f"{signal_date}: selected {len(selected_stocks)} < {args.top_n}", flush=True)
            continue

        period_id += 1
        target_n = len(selected_stocks)
        schedules.append({
            "period_id": period_id, "signal_date": signal_date,
            "entry_date": entry_date, "exit_order_date": exit_order_date,
            "exit_date": exit_date, "target_count": target_n,
            "factor": "multifactor_rotation_raw_corr",
        })
        for rank, j in enumerate(selected_stocks, start=1):
            targets.append({
                "period_id": period_id, "signal_date": signal_date,
                "entry_date": entry_date, "exit_date": exit_date,
                "local_symbol": stocks[j], "symbol": map_symbol(stocks[j]),
                "factor": "multifactor_rotation_raw_corr",
                "factor_value": float(composite[j]), "rank": rank,
                "weight": 1.0 / target_n,
            })
        for row in current:
            factor_usage[row["factor"]] = factor_usage.get(row["factor"], 0) + 1

    if not schedules or not targets:
        raise RuntimeError("没有生成任何信号")

    args.output_dir.mkdir(parents=True, exist_ok=False)
    schedule_fields = ["period_id", "signal_date", "entry_date",
                       "exit_order_date", "exit_date", "target_count", "factor"]
    target_fields = ["period_id", "signal_date", "entry_date", "exit_date",
                     "local_symbol", "symbol", "factor", "factor_value",
                     "rank", "weight"]
    write_csv(args.output_dir / "schedules.csv", schedules, schedule_fields)
    write_csv(args.output_dir / "targets.csv", targets, target_fields)

    calendar = []
    last = rebalance_indices[-1] + HOLDING_DAYS + 1
    for i in range(rebalance_indices[0], last + 1):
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
        "factor": "multifactor_rotation_raw_corr",
        "factor_representation": "raw_factor",
        "factor_cache_fingerprint": cache.metadata["fingerprint"],
        "neutralization": "skipped",
        "factor_transform": "direction-aligned raw zscore; equal factor weight",
        "universe": "沪深A股（剔除北交所）",
        "exclude_exchanges": ["BJSE"],
        "excluded_factors": sorted(EXCLUDED_FACTORS),
        "rotation_mode": "rolling_top_k_equal_weight",
        "n_factors": args.n_factors,
        "rotation_period_days": args.rotation_days,
        "ic_lookback_days": args.ic_lookback,
        "ic_lag_days": args.ic_lag,
        "correlation_lookback_days": args.corr_lookback,
        "correlation_sample_step": HOLDING_DAYS,
        "correlation_metric": "mean(abs(daily_cross_section_spearman))",
        "correlation_threshold": args.max_correlation,
        "top_n": args.top_n,
        "candidate_n": args.candidate_n,
        "holding_period_days": HOLDING_DAYS,
        "rebalance_days": HOLDING_DAYS,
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
        "factor_usage": factor_usage,
        "rotor_log": rotor_log,
        "rules": {
            "selection": "每60个交易日按过去732日5日Rank IC绝对值选前5个原始因子",
            "correlation": "候选与已选因子的平均绝对截面Spearman相关性必须<0.7；高相关保留IC最高者",
            "direction": "方向取同一IC窗口均值符号",
            "combination": "原始因子按方向对齐后横截面zscore等权合成",
            "signal_filter": "信号日剔除ST、停牌、收盘涨/跌停、无flags",
            "entry_execution": "入场日剔除ST、停牌、开盘涨/跌停",
            "exit_execution": "卖出执行日停牌/跌停不卖，保留残仓",
            "weights": f"每只股票权重1/{args.top_n}",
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
