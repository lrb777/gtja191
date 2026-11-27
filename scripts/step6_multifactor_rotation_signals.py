# coding=utf-8
"""Generate multi-factor rotation signals for the Goldminer v1.3 backtest.

At each rotation boundary the factors with the strongest trailing 5-day Rank IC
are selected, their neutralized values are cross-sectionally z-scored, and the
direction is taken from the same trailing IC window. The selected factors are
held for the next rotation period and rebalanced every five trading days.

Usage:
    python scripts/step6_multifactor_rotation_signals.py
    python scripts/step6_multifactor_rotation_signals.py --n-factors 3 --lookback 488
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from config.settings import DATA_PROCESSED, DATA_RAW, OUTPUT

HOLDING_DAYS = 5
DEFAULT_ROTATION_DAYS = 60
DEFAULT_LOOKBACK = 732
DEFAULT_N_FACTORS = 5
DEFAULT_TOP_N = 200
DEFAULT_CANDIDATE_N = 500
BACKTEST_START = "2021-01-01"
BACKTEST_END = "2026-08-31"
MIN_IC_DAYS = 20
MIN_FINITE_STOCKS = 100


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def map_symbol(local_symbol: str) -> str:
    match = re.fullmatch(r"([0-9]{6})\.(SH|SZ|BJ)", str(local_symbol))
    if match is None:
        raise ValueError(f"无法映射股票代码: {local_symbol}")
    exchange = {"SH": "SHSE", "SZ": "SZSE", "BJ": "BJSE"}[match[2]]
    return f"{exchange}.{match[1]}"


def load_neutral_cache():
    from src.data.neutral_cache import NeutralFactorCache

    cache_root = Path(DATA_PROCESSED) / "factor_neutralized"
    pointer = json.loads((cache_root / "latest.json").read_text(encoding="utf-8"))
    fingerprint = pointer.get("fingerprint")
    if not isinstance(fingerprint, str):
        raise ValueError("factor_neutralized/latest.json 缺少 fingerprint")
    manifest = json.loads(
        (cache_root / fingerprint / "manifest.json").read_text(encoding="utf-8")
    )
    if manifest.get("complete") is not True:
        raise ValueError("中性化缓存未完成")
    cache = NeutralFactorCache(
        DATA_PROCESSED, manifest["metadata"], manifest["shape"],
        manifest["horizons"], _readonly=True,
    )
    return cache


def load_flags(path: Path, dates: set[str]):
    flags = pd.read_parquet(path)
    flags["trade_date"] = pd.to_datetime(flags["trade_date"]).dt.strftime("%Y-%m-%d")
    flags = flags[flags["trade_date"].isin(dates)].copy()
    flags = flags.drop_duplicates(["trade_date", "ts_code"], keep="last")
    by_date = {day: group for day, group in flags.groupby("trade_date")}
    return flags, by_date


def signal_tradable(flags_by_date, day):
    group = flags_by_date.get(day)
    if group is None:
        return set()
    suspended = group["is_suspended"].fillna(1).astype(int) != 0
    is_st = group["is_st"].fillna(1).astype(int) != 0
    limit = pd.to_numeric(group["limit_status"], errors="coerce")
    hit = limit.isna() | limit.isin([2, 3, 5, 6])
    return set(group.loc[~(suspended | is_st | hit), "ts_code"])


def write_csv(path: Path, rows, fields):
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default=BACKTEST_START)
    parser.add_argument("--end", default=BACKTEST_END)
    parser.add_argument("--rotation-days", type=int, default=DEFAULT_ROTATION_DAYS)
    parser.add_argument("--lookback", type=int, default=DEFAULT_LOOKBACK)
    parser.add_argument("--n-factors", type=int, default=DEFAULT_N_FACTORS)
    parser.add_argument("--top-n", type=int, default=DEFAULT_TOP_N)
    parser.add_argument("--candidate-n", type=int, default=DEFAULT_CANDIDATE_N)
    parser.add_argument("--ic-lag", type=int, default=HOLDING_DAYS,
                        help="IC 窗口截止日相对信号日的滞后交易日")
    parser.add_argument("--flags-path", type=Path,
                        default=Path(DATA_RAW) / "stock_flags.parquet")
    parser.add_argument("--output-dir", type=Path,
                        default=Path(OUTPUT) / "goldminer_multifactor" /
                        "signals_multifactor_rotation")
    args = parser.parse_args()

    if (args.rotation_days <= 0 or args.lookback <= 0 or args.n_factors <= 0
            or args.top_n <= 0 or args.candidate_n < args.top_n
            or args.ic_lag < 0):
        parser.error("invalid rotation/lookback/factor/target parameters")
    if not args.flags_path.is_file():
        raise FileNotFoundError(f"缺少 stock_flags: {args.flags_path}")
    if args.output_dir.exists():
        raise SystemExit(f"输出目录已存在: {args.output_dir}")

    cache = load_neutral_cache()
    dates = np.load(Path(DATA_PROCESSED) / "dates.npy", allow_pickle=True)
    stocks = np.load(Path(DATA_PROCESSED) / "stocks.npy", allow_pickle=True).astype(str)
    with np.load(Path(DATA_PROCESSED) / "panel.npz") as panel:
        eligible = panel["quote_valid"] & panel["ipo_eligible"]
    daily_ic = np.load(cache.load_artifact("daily_ic.npy"))
    columns = json.loads(
        cache.load_artifact("daily_ic_columns.json").read_text(encoding="utf-8")
    )
    if daily_ic.shape != (len(dates), len(columns)):
        raise ValueError("daily_ic 与 dates/factor columns 形状不一致")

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
    needed_dates = signal_dates | entry_dates | exit_order_dates
    flags, flags_by_date = load_flags(args.flags_path, needed_dates)

    factor_arrays = {}

    def factor_row(name: str, t: int):
        if name not in factor_arrays:
            factor_arrays[name] = cache.load_factor(name)
        return np.asarray(factor_arrays[name][t], dtype=np.float64)

    schedules = []
    targets = []
    rotor_log = []
    factor_usage = {}
    current = None
    period_id = 0

    for t in rebalance_indices:
        t5 = t + HOLDING_DAYS
        t6 = t5 + 1
        if t6 >= len(dates):
            break
        signal_date = str(dates[t])[:10]
        entry_date = str(dates[t + 1])[:10]
        exit_order_date = str(dates[t5])[:10]
        exit_date = str(dates[t6])[:10]

        tradable = signal_tradable(flags_by_date, signal_date)
        if not tradable:
            print(f"{signal_date}: signal flags unavailable, skip", flush=True)
            continue
        tradable_mask = np.isin(stocks, list(tradable))

        if t in rotor_boundaries:
            ic_end = max(0, t - args.ic_lag)
            ic_start = max(0, ic_end - args.lookback)
            window = daily_ic[ic_start:ic_end]
            if window.shape[0] < MIN_IC_DAYS:
                raise ValueError(f"{signal_date}: IC 回看窗口不足")
            counts = np.isfinite(window).sum(axis=0)
            sums = np.nansum(window, axis=0)
            means = np.full(len(columns), np.nan, dtype=np.float64)
            usable_columns = counts > 0
            means[usable_columns] = sums[usable_columns] / counts[usable_columns]
            valid = (counts >= MIN_IC_DAYS) & np.isfinite(means) & (means != 0)
            if valid.sum() < args.n_factors:
                raise ValueError(f"{signal_date}: 可选因子不足 {args.n_factors} 个")
            order = np.flatnonzero(valid)
            order = order[np.argsort(-np.abs(means[order]), kind="stable")]
            base_mask = eligible[t] & tradable_mask
            chosen = []
            for i in order:
                if len(chosen) == args.n_factors:
                    break
                name = columns[int(i)]
                available = np.isfinite(factor_row(name, t)) & base_mask
                if available.sum() < MIN_FINITE_STOCKS:
                    continue
                chosen.append(dict(
                    factor=name, ic_mean=float(means[int(i)]),
                    direction=1 if means[int(i)] > 0 else -1,
                ))
            if len(chosen) < args.n_factors:
                raise ValueError(f"{signal_date}: 可交易因子不足 {args.n_factors} 个")
            current = chosen
            rotor_log.append({
                "signal_date": signal_date,
                "factors": [row["factor"] for row in current],
                "ic_mean": [round(row["ic_mean"], 6) for row in current],
                "directions": [row["direction"] for row in current],
            })
            print(f"{signal_date}: {[row['factor'] for row in current]}", flush=True)
        if current is None:
            raise RuntimeError("first rotation boundary did not produce a factor set")

        base_mask = eligible[t] & tradable_mask
        rows = []
        usable_factors = []
        for row in current:
            values = factor_row(row["factor"], t)
            if (np.isfinite(values) & base_mask).sum() < MIN_FINITE_STOCKS:
                continue
            rows.append(values)
            usable_factors.append(row)
        if not rows:
            print(f"{signal_date}: no finite rotation factors, skip", flush=True)
            continue
        common = base_mask.copy()
        for values in rows:
            common &= np.isfinite(values)
        if common.sum() < 20:
            print(f"{signal_date}: finite universe too small, skip", flush=True)
            continue
        composite = np.zeros(len(stocks), dtype=np.float64)
        for values, row in zip(rows, usable_factors):
            x = values[common] * row["direction"]
            std = float(np.std(x))
            if not np.isfinite(std) or std == 0:
                continue
            z = (x - float(np.mean(x))) / std
            tmp = np.zeros(len(stocks), dtype=np.float64)
            tmp[common] = z
            composite += tmp
        if not np.any(composite):
            print(f"{signal_date}: composite std invalid, skip", flush=True)
            continue
        composite /= len(rows)
        valid_idx = np.flatnonzero(common)
        if len(valid_idx) < args.top_n:
            print(f"{signal_date}: tradable universe {len(valid_idx)} < top_n", flush=True)
            continue
        order = valid_idx[np.argsort(-composite[valid_idx], kind="stable")]
        selected = order[:args.candidate_n]
        selected = selected[:args.top_n]

        period_id += 1
        target_n = len(selected)
        schedules.append({
            "period_id": period_id, "signal_date": signal_date,
            "entry_date": entry_date, "exit_order_date": exit_order_date,
            "exit_date": exit_date, "target_count": target_n,
            "factor": "multifactor_rotation",
        })
        for rank, j in enumerate(selected, start=1):
            targets.append({
                "period_id": period_id, "signal_date": signal_date,
                "entry_date": entry_date, "exit_date": exit_date,
                "local_symbol": str(stocks[j]), "symbol": map_symbol(str(stocks[j])),
                "factor": "multifactor_rotation",
                "factor_value": float(composite[j]), "rank": rank,
                "weight": 1.0 / target_n,
            })
        for row in current:
            factor_usage[row["factor"]] = factor_usage.get(row["factor"], 0) + 1

    if not schedules:
        raise RuntimeError("没有生成任何信号")
    if not targets:
        raise RuntimeError("没有生成任何目标股票")

    args.output_dir.mkdir(parents=True, exist_ok=False)
    schedule_fields = ["period_id", "signal_date", "entry_date",
                       "exit_order_date", "exit_date", "target_count", "factor"]
    target_fields = ["period_id", "signal_date", "entry_date", "exit_date",
                     "local_symbol", "symbol", "factor", "factor_value",
                     "rank", "weight"]
    write_csv(args.output_dir / "schedules.csv", schedules, schedule_fields)
    write_csv(args.output_dir / "targets.csv", targets, target_fields)

    calendar = []
    last_t6 = rebalance_indices[-1] + HOLDING_DAYS + 1
    for i in range(rebalance_indices[0], last_t6 + 1):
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
        "factor": "multifactor_rotation",
        "factor_representation": "industry_size_ols_residual",
        "factor_cache_fingerprint": cache.metadata["fingerprint"],
        "universe": "沪深A股（剔除北交所）",
        "exclude_exchanges": ["BJSE"],
        "factor_pool_size": len(columns),
        "rotation_mode": "rolling_top_k_equal_weight",
        "n_factors": args.n_factors,
        "rotation_period_days": args.rotation_days,
        "ic_lookback_days": args.lookback,
        "ic_lag_days": args.ic_lag,
        "ic_metric": "中性化5日Rank IC均值",
        "holding_period_days": HOLDING_DAYS,
        "rebalance_days": HOLDING_DAYS,
        "top_n": args.top_n,
        "candidate_n": args.candidate_n,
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
            "selection": "每60个交易日按过去lookback日5日Rank IC绝对值选前K个因子",
            "direction": "使用同一回看窗口的IC均值符号，正IC买高、负IC买低",
            "combination": "选中因子按方向对齐后横截面zscore等权合成",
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
