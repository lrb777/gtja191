# coding=utf-8
"""Build a top-N-factor equal-weight signal from an existing rolling-correlation signal.

The source signal has already completed daily correlation filtering and factor
selection.  For each factor-rotation date this script keeps the first N selected
factors by the source's IC-priority order, uses their frozen IC directions, and
recomputes the top-N stock portfolio every five sessions with equal factor
weights 1/N and equal stock weights 1/top_n.

No correlation matrix is recomputed and the source signal is never modified.
"""
from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from config.settings import DATA_PROCESSED, DATA_RAW, OUTPUT
from step6_all_factors_equal_weight_signals import (
    _json_write, _load_cache, _validate_axes, _write_flags, compose_equal_weight,
)
from step6_multifactor_rotation_signals import (
    load_flags, map_symbol, sha256_file, signal_tradable, write_csv,
)
from src.strategy.style_neutral_model import _industry_mapping, _style_panel

HOLDING_DAYS = 5
FACTOR_NAME = "rolling_corr_selected_top5_equal_weight"


def _read_source(source_dir, n_factors, top_n, candidate_n, max_periods):
    source_dir = Path(source_dir)
    manifest = json.loads((source_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("complete") is not True:
        raise ValueError("源信号未完成")
    schedules = pd.read_csv(source_dir / "schedules.csv", encoding="utf-8-sig")
    selection = pd.read_csv(source_dir / "factor_selection.csv", encoding="utf-8-sig")
    required_schedule = {"period_id", "signal_date", "entry_date",
                         "exit_order_date", "exit_date"}
    required_selection = {"rotation_date", "selection_order", "factor", "direction"}
    if not required_schedule <= set(schedules.columns):
        raise ValueError("源 schedules.csv 缺少字段")
    if not required_selection <= set(selection.columns):
        raise ValueError("源 factor_selection.csv 缺少字段")
    if max_periods is not None:
        if type(max_periods) is not int or max_periods < 1:
            raise ValueError("max_periods 须为正整数")
        schedules = schedules.head(max_periods).copy()
    if schedules.empty:
        raise ValueError("源信号没有调仓期")
    selection = selection.sort_values(["rotation_date", "selection_order"]).copy()
    rotation_dates = sorted(selection["rotation_date"].astype(str).unique())
    if not rotation_dates:
        raise ValueError("源信号没有因子选择记录")
    top = selection.groupby("rotation_date", sort=True).head(n_factors).copy()
    counts = top.groupby("rotation_date").size()
    if (counts < n_factors).any():
        raise ValueError("源信号有旋转日可选因子不足")
    if top["direction"].isna().any() or not top["direction"].isin([-1, 1]).all():
        raise ValueError("源因子方向无效")
    return source_dir, manifest, schedules, top, rotation_dates, n_factors, top_n, candidate_n


def _rotation_for(day, rotation_dates):
    index = bisect.bisect_right(rotation_dates, day) - 1
    if index < 0:
        raise ValueError(f"{day} 之前没有因子旋转记录")
    return rotation_dates[index]


def build(args):
    source_dir, source_manifest, schedules, top, rotation_dates, n_factors, top_n, candidate_n = _read_source(
        args.source_dir, args.n_factors, args.top_n, args.candidate_n, args.max_periods)

    cache = _load_cache(DATA_PROCESSED)
    dates = np.load(Path(DATA_PROCESSED) / "dates.npy", allow_pickle=True)
    stocks = np.load(Path(DATA_PROCESSED) / "stocks.npy", allow_pickle=True).astype(str)
    _validate_axes(cache, DATA_PROCESSED, dates, stocks)
    if any(not symbol.endswith((".SH", ".SZ")) for symbol in stocks):
        raise ValueError("股票轴含非沪深股票")

    axis = pd.DatetimeIndex(pd.to_datetime(dates))
    signal_indices = []
    for day in schedules["signal_date"].astype(str):
        t = axis.get_loc(pd.Timestamp(day))
        if t + HOLDING_DAYS + 1 > len(axis):
            raise ValueError(f"{day} 缺少 T+6 观察日")
        signal_indices.append(t)

    with np.load(Path(DATA_PROCESSED) / "panel.npz") as z:
        panel = {name: z[name] for name in
                 ("quote_open", "quote_close", "quote_valid", "ipo_eligible", "circ_mv")}
    eligible = panel["quote_valid"] & panel["ipo_eligible"]
    industry, _ = _industry_mapping(stocks)
    styles = _style_panel(panel, eligible)
    bases = (eligible[signal_indices] & (industry[None, :] >= 0)
             & np.isfinite(styles[:, signal_indices]).all(axis=0))

    needed_dates = set(schedules["signal_date"].astype(str))
    needed_dates |= set(schedules["entry_date"].astype(str))
    needed_dates |= set(schedules["exit_order_date"].astype(str))
    flags, flags_by_date = load_flags(Path(args.flags_path), needed_dates)

    unique_factors = sorted(top["factor"].unique())
    factor_values = {}
    for name in unique_factors:
        full = np.asarray(cache.load_factor(name), dtype=np.float64)
        factor_values[name] = np.asarray(full[signal_indices], dtype=np.float64)
        print(f"已加载因子 {name}", flush=True)

    output = Path(args.output_dir)
    if output.exists():
        raise FileExistsError(f"输出目录已存在：{output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    pending = output.with_name("." + output.name + ".pending")
    if pending.exists():
        raise FileExistsError(f"输出临时目录已存在：{pending}")
    pending.mkdir()

    targets, output_schedules, selected_rows, sample_rows, factor_rows = [], [], [], [], []
    selected_rotations = set()
    try:
        for position, (_, row) in enumerate(schedules.iterrows()):
            day = str(row["signal_date"])
            rotation = _rotation_for(day, rotation_dates)
            current = top[top["rotation_date"].astype(str) == rotation]
            if len(current) != n_factors:
                raise ValueError(f"{day}: 旋转日 {rotation} 因子数不是 {n_factors}")
            names = list(current["factor"])
            directions = current["direction"].to_numpy(dtype=np.float64)
            raw = np.stack([factor_values[name][position] for name in names])
            base = bases[position] & np.isin(stocks, list(signal_tradable(flags_by_date, day)))
            score, sample, coverage, diagnostics = compose_equal_weight(raw, base, directions)
            if not any(item["status"] == "ok" for item in diagnostics):
                raise ValueError(f"{day}: 所有因子截面无效")
            if sample.sum() < candidate_n:
                raise ValueError(f"{day}: 有效股票 {sample.sum()} 只，少于候选数 {candidate_n}")
            valid = np.flatnonzero(sample)
            order = valid[np.lexsort((stocks[valid], -score[valid]))][:candidate_n]
            schedule = {key: row[key] for key in
                        ("period_id", "signal_date", "entry_date", "exit_order_date", "exit_date")}
            schedule.update(target_count=top_n, candidate_count=len(order), factor=FACTOR_NAME)
            output_schedules.append(schedule)
            for rank, index in enumerate(order, 1):
                targets.append({
                    "period_id": row["period_id"], "signal_date": day,
                    "entry_date": row["entry_date"], "exit_date": row["exit_date"],
                    "local_symbol": stocks[index], "symbol": map_symbol(stocks[index]),
                    "factor": FACTOR_NAME, "factor_value": float(score[index]),
                    "rank": rank, "weight": 1.0 / top_n, "coverage": float(coverage[index]),
                })
            sample_rows.append({
                "period_id": row["period_id"], "signal_date": day, "rotation_date": rotation,
                "n_factors": n_factors, "base_stocks": int(base.sum()),
                "sample_stocks": int(sample.sum()),
                "sample_symbols_sha256": hashlib.sha256("\n".join(stocks[sample]).encode()).hexdigest(),
                "constant_or_unavailable_factors": sum(d["status"] != "ok" for d in diagnostics),
            })
            factor_rows.extend({"signal_date": day, "factor": name, **detail}
                               for name, detail in zip(names, diagnostics))
            if rotation not in selected_rotations:
                selected_rotations.add(rotation)
                selected_rows.extend({
                    "rotation_date": rotation, "selection_order": int(item["selection_order"]),
                    "factor": item["factor"], "ic_mean": float(item["ic_mean"]),
                    "ic_days": int(item["ic_days"]), "direction": int(item["direction"]),
                    "factor_weight": float(item["direction"]) / n_factors,
                } for _, item in current.iterrows())
            print(f"{position + 1}/{len(schedules)} {day}: {n_factors}因子，样本{sample.sum()}只，目标{top_n}只", flush=True)

        calendar = pd.read_csv(source_dir / "calendar.csv", encoding="utf-8-sig").to_dict("records")
        tables = {
            "schedules.csv": output_schedules,
            "targets.csv": targets,
            "calendar.csv": calendar,
            "factor_selection.csv": selected_rows,
            "sample_diagnostics.csv": sample_rows,
            "factor_diagnostics.csv": factor_rows,
        }
        files = {}
        for filename, rows in tables.items():
            write_csv(pending / filename, rows, list(rows[0]))
            files[filename] = {"rows": len(rows), "sha256": sha256_file(pending / filename)}
        flags_meta = _write_flags(pending, targets, output_schedules, flags)
        for name, spec in flags_meta.items():
            files[f"{name}_flags.csv"] = spec
        manifest = {
            "schema_version": 1, "complete": True,
            "created_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
            "factor": FACTOR_NAME, "factor_representation": "raw_factor",
            "source_signal_dir": str(source_dir),
            "source_manifest_sha256": sha256_file(source_dir / "manifest.json"),
            "source_schedules_sha256": sha256_file(source_dir / "schedules.csv"),
            "source_factor_selection_sha256": sha256_file(source_dir / "factor_selection.csv"),
            "factor_cache_fingerprint": cache.metadata["fingerprint"],
            "selected_factors_per_rotation": n_factors,
            "selection_rule": "first N source greedy survivors by IC-priority order per rotation",
            "factor_transform": "raw cross-section zscore; equal factor weights 1/N",
            "missing_factor_rule": "coverage>=0.5; missing or constant contribution zero; fixed divisor N",
            "direction_rule": "source frozen direction; no future IC used",
            "top_n": top_n, "candidate_n": candidate_n,
            "holding_period_days": HOLDING_DAYS, "rebalance_days": HOLDING_DAYS,
            "period_count": len(output_schedules), "target_row_count": len(targets),
            "calendar_row_count": len(calendar),
            "first_signal_date": output_schedules[0]["signal_date"],
            "last_signal_date": output_schedules[-1]["signal_date"],
            "flags": flags_meta, "files": files,
        }
        _json_write(pending / "manifest.json", manifest)
        pending.rename(output)
    except BaseException:
        shutil.rmtree(pending, ignore_errors=True)
        raise
    print(f"完成：{output}", flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path,
                        default=Path(OUTPUT) / "goldminer_multifactor" /
                        "signals_rolling_corr1250_rotate60_abs0p7_top400_pandas")
    parser.add_argument("--output-dir", type=Path,
                        default=Path(OUTPUT) / "goldminer_multifactor" /
                        "signals_rolling_corr1250_rotate60_abs0p7_top5f_top400_pandas")
    parser.add_argument("--n-factors", type=int, default=5)
    parser.add_argument("--top-n", type=int, default=400)
    parser.add_argument("--candidate-n", type=int, default=None)
    parser.add_argument("--max-periods", type=int, default=None)
    parser.add_argument("--flags-path", type=Path, default=Path(DATA_RAW) / "stock_flags.parquet")
    args = parser.parse_args()
    if args.n_factors < 1 or args.top_n < 1:
        parser.error("n-factors 和 top-n 必须为正整数")
    if args.candidate_n is None:
        args.candidate_n = args.top_n
    if args.candidate_n < args.top_n:
        parser.error("candidate-n 不能小于 top-n")
    build(args)


if __name__ == "__main__":
    main()
