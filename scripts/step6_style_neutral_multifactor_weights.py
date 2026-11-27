# coding=utf-8
"""Generate style-neutral multifactor target weights.

This is an offline research implementation of the four-step model:

1. residualize each raw factor on industry, size, 20-day momentum and 20-day
   volatility, then cross-sectionally standardize;
2. estimate rolling 5-day factor returns with cross-sectional regressions;
3. average the last 250 factor-return observations and form predicted alpha;
4. solve a long-only benchmark-relative optimization with an L1 turnover cost.

The script writes weights and factor returns only.  It does not send orders.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import linprog

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from config.settings import DATA_RAW, DATA_PROCESSED, OUTPUT
from src.data.panel_utils import build_forward_returns
from src.data.raw_cache import RawFactorCache

# Legacy entry point: keep main() unchanged and preserve historical imports.
# Helper globals belong to the shared model; redirect input paths there.
from src.strategy.style_neutral_model import (
    HOLDING_DAYS,
    FACTOR_RETURN_WINDOW,
    MIN_COVERAGE,
    TRANSACTION_COST,
    INDUSTRY_TOLERANCE,
    STYLE_TOLERANCE,
    EXCLUDED_FACTORS,
    STYLE_NAMES,
    _load_raw_cache,
    _industry_mapping,
    _dummy_matrix,
    _gm_symbol,
    _zscore_rows,
    _style_panel,
    _load_flags,
    _flag_source,
    _load_index_weights,
    _benchmark_weights,
    _design,
    _factor_exposure,
    _factor_return,
    _optimize_weights,
    fit_factor_return_details,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path,
                        default=Path(OUTPUT) / "style_neutral_multifactor" / "weights")
    parser.add_argument("--work-dir", type=Path,
                        default=Path(os.environ.get("GTJA_WORK_DIR", "D:/gtja191_work")))
    parser.add_argument("--max-periods", type=int, default=None)
    parser.add_argument("--max-weight", type=float, default=0.0025)
    args = parser.parse_args()
    if not 0 < args.max_weight <= 1:
        parser.error("max-weight must be in (0, 1]")
    if args.output_dir.exists():
        raise SystemExit(f"输出目录已存在: {args.output_dir}")

    cache = _load_raw_cache()
    dates = np.load(Path(DATA_PROCESSED) / "dates.npy", allow_pickle=True)
    stocks = np.load(Path(DATA_PROCESSED) / "stocks.npy", allow_pickle=True).astype(str)
    date_index = pd.DatetimeIndex(pd.to_datetime(dates))
    columns = json.loads(cache.load_artifact("daily_ic_columns.json").read_text(encoding="utf-8"))
    factor_names = [name for name in columns if name not in EXCLUDED_FACTORS]
    factor_count = len(factor_names)
    with np.load(Path(DATA_PROCESSED) / "panel.npz") as panel:
        panel_data = {key: panel[key] for key in (
            "quote_open", "quote_close", "quote_valid", "ipo_eligible",
            "circ_mv", "panel_schema_version",
        )}
    eligible = panel_data["quote_valid"] & panel_data["ipo_eligible"]
    industry, industry_count = _industry_mapping(stocks)
    dummy = _dummy_matrix(industry, industry_count)
    style_z = _style_panel(panel_data, eligible)
    forward = build_forward_returns(panel_data, HOLDING_DAYS, dates=dates)
    index_weights = _load_index_weights()

    earliest = np.flatnonzero(date_index >= pd.Timestamp("2015-01-01"))[0]
    first_target = date_index.get_loc(pd.Timestamp("2021-01-04"))
    start = first_target - ((first_target - earliest) // HOLDING_DAYS) * HOLDING_DAYS
    all_indices = list(range(start, len(dates) - HOLDING_DAYS - 1, HOLDING_DAYS))
    all_days = {str(dates[t])[:10] for t in all_indices}
    tradeable_by_day = _load_flags(all_days)
    target_indices = [t for t in all_indices if date_index[t] >= pd.Timestamp("2021-01-04")]
    if args.max_periods is not None:
        target_indices = target_indices[:args.max_periods]
    target_set = set(target_indices)

    raw_path = args.work_dir / f"raw_factors_{cache.metadata['fingerprint'][:12]}.npy"
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    expected_shape = (factor_count, len(dates), len(stocks))
    if raw_path.is_file():
        raw_mem = np.lib.format.open_memmap(raw_path, mode="r+")
        if raw_mem.shape != expected_shape:
            raise ValueError("已有原始因子矩阵形状不匹配")
    else:
        raw_mem = np.lib.format.open_memmap(raw_path, mode="w+", dtype=np.float64,
                                           shape=expected_shape)
        for index, name in enumerate(factor_names):
            raw_mem[index] = cache.load_factor(name)
            raw_mem.flush()
            if (index + 1) % 10 == 0:
                print(f"raw matrix {index + 1}/{factor_count}", flush=True)

    factor_returns = []
    factor_return_dates = []
    weight_rows = []
    schedules = []
    period_id = 0
    previous = np.zeros(len(stocks), dtype=np.float64)
    for position, t in enumerate(all_indices):
        day = str(dates[t])[:10]
        tradeable = tradeable_by_day.get(day, set())
        if not tradeable:
            factor_returns.append(np.full(factor_count, np.nan))
            factor_return_dates.append(day)
            continue
        base = (eligible[t] & np.isin(stocks, list(tradeable)) & (industry >= 0)
                & np.isfinite(style_z[:, t, :]).all(axis=0))
        exposure, base, coverage = _factor_exposure(
            raw_mem, factor_count, style_z, dummy, base, t
        )
        raw_return = (None if exposure is None else
                      _factor_return(exposure, base, forward, t, style_z, dummy))
        if t in target_set:
            history = np.asarray(factor_returns[-FACTOR_RETURN_WINDOW:], dtype=np.float64)
            if len(history) == 0 or np.isfinite(history).sum() == 0:
                raise ValueError(f"{day}: 没有可用的历史因子收益率")
            mean_factor = np.nanmean(history, axis=0)
            mean_factor = np.where(np.isfinite(mean_factor), mean_factor, 0.0)
            alpha = np.full(len(stocks), np.nan, dtype=np.float64)
            if exposure is not None:
                alpha[base] = exposure[base] @ mean_factor
            benchmark = _benchmark_weights(index_weights, day, stocks)
            style = style_z[:, t, :].T
            n_stock = len(stocks)
            stock_indices = np.flatnonzero(base & np.isfinite(alpha)
                                           & np.isfinite(style).all(axis=1))
            if len(stock_indices) >= 100:
                local_style = style[stock_indices]
                local_industry = dummy[stock_indices]
                local_alpha = alpha[stock_indices]
                local_bench = benchmark[stock_indices]
                weights, status, solved_n = _optimize_weights(
                    local_alpha, local_style, local_industry, local_bench,
                    previous[stock_indices], day, args.max_weight,
                )
                if weights is not None:
                    period_id += 1
                    entry_day = str(dates[t + 1])[:10]
                    exit_order_day = str(dates[t + HOLDING_DAYS])[:10]
                    exit_day = str(dates[t + HOLDING_DAYS + 1])[:10]
                    previous = np.zeros(n_stock, dtype=np.float64)
                    previous[stock_indices] = weights
                    count = 0
                    for index, value in zip(stock_indices, weights):
                        if value > 1e-8:
                            count += 1
                            weight_rows.append({
                                "period_id": period_id, "date": day,
                                "entry_date": entry_day,
                                "exit_order_date": exit_order_day,
                                "exit_date": exit_day,
                                "local_symbol": stocks[index],
                                "symbol": _gm_symbol(stocks[index]),
                                "weight": float(value), "alpha": float(alpha[index]),
                                "coverage": float(coverage[index]),
                            })
                    schedules.append({
                        "period_id": period_id, "signal_date": day,
                        "entry_date": entry_day,
                        "exit_order_date": exit_order_day,
                        "exit_date": exit_day, "target_count": count,
                        "factor": "style_neutral_multifactor",
                    })
                else:
                    print(f"{day}: optimizer failed: {status}", flush=True)
        factor_returns.append(np.full(factor_count, np.nan) if raw_return is None else raw_return)
        factor_return_dates.append(day)
        if (position + 1) % 25 == 0:
            print(f"processed {position + 1}/{len(all_indices)}", flush=True)

    args.output_dir.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(weight_rows).to_csv(args.output_dir / "weights.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(schedules).to_csv(args.output_dir / "schedules.csv", index=False, encoding="utf-8-sig")
    calendar_start = target_indices[0]
    calendar_end = min(target_indices[-1] + HOLDING_DAYS + 2, len(dates))
    calendar = pd.DataFrame({
        "date": [str(dates[i])[:10] for i in range(calendar_start, calendar_end)]
    })
    calendar.to_csv(args.output_dir / "calendar.csv", index=False, encoding="utf-8-sig")

    entry_dates = {row["entry_date"] for row in weight_rows}
    exit_dates = {row["exit_order_date"] for row in weight_rows}
    flags = _flag_source(entry_dates | exit_dates)
    flag_columns = ["date", "symbol", "is_suspended", "is_st",
                    "limit_status", "is_open_limit", "listed_trading_days"]
    entry_keys = pd.DataFrame([
        {"date": row["entry_date"], "symbol": row["symbol"],
         "local_symbol": row["local_symbol"]} for row in weight_rows
    ])
    symbol_map = {row["local_symbol"]: row["symbol"] for row in weight_rows}
    exit_symbols = sorted(symbol_map)
    exit_keys = pd.DataFrame([
        {"date": day, "symbol": symbol_map[local], "local_symbol": local}
        for day in sorted(exit_dates)
        for local in exit_symbols
    ])
    flag_counts = {}
    for phase, keys in (("entry", entry_keys), ("exit", exit_keys)):
        merged = keys.merge(flags, left_on=["date", "local_symbol"],
                            right_on=["trade_date", "ts_code"], how="left")
        merged["is_suspended"] = merged["is_suspended"].fillna(1).astype(int)
        merged["is_st"] = merged["is_st"].fillna(1).astype(int)
        merged["is_open_limit"] = merged["is_open_limit"].fillna(1).astype(int)
        merged["limit_status"] = merged["limit_status"].fillna(9).astype(int)
        merged["listed_trading_days"] = merged["listed_trading_days"].fillna(-1).astype(int)
        merged[flag_columns].to_csv(
            args.output_dir / f"{phase}_flags.csv", index=False, encoding="utf-8-sig")
        flag_counts[phase] = len(merged)

    np.save(args.output_dir / "factor_returns.npy", np.asarray(factor_returns, dtype=np.float64))
    pd.DataFrame({"date": factor_return_dates}).to_csv(
        args.output_dir / "factor_return_dates.csv", index=False, encoding="utf-8-sig")
    manifest = {
        "factor": "style_neutral_multifactor_weights",
        "factor_names": factor_names,
        "excluded_factors": sorted(EXCLUDED_FACTORS),
        "factor_count": factor_count,
        "styles": list(STYLE_NAMES),
        "industry": "申万一级行业",
        "holding_days": HOLDING_DAYS,
        "factor_return_window": FACTOR_RETURN_WINDOW,
        "min_coverage": MIN_COVERAGE,
        "transaction_cost": TRANSACTION_COST,
        "industry_tolerance": INDUSTRY_TOLERANCE,
        "style_tolerance": STYLE_TOLERANCE,
        "max_weight": args.max_weight,
        "benchmark": "000905.SH",
        "first_weight_date": weight_rows[0]["date"] if weight_rows else None,
        "last_weight_date": weight_rows[-1]["date"] if weight_rows else None,
        "weight_rows": len(weight_rows),
        "factor_return_rows": len(factor_returns),
        "flags": {
            "entry": {"file": "entry_flags.csv", "rows": flag_counts["entry"]},
            "exit": {"file": "exit_flags.csv", "rows": flag_counts["exit"],
                     "symbols": len(exit_symbols), "dates": len(exit_dates)},
        },
        "raw_cache_fingerprint": cache.metadata["fingerprint"],
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"weights saved: {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
