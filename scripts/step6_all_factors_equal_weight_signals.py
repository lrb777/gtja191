# coding=utf-8
"""All raw factors, historical-IC direction, equal factor weights.

Align the factor pool, signal dates and signal-day stock eligibility with the
saved style-neutral experiment. No neutralization, return regression, factor
selection or portfolio optimizer is applied. Write Goldminer signal files only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import zipfile

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from config.settings import DATA_PROCESSED, DATA_RAW, OUTPUT
from src.data.raw_cache import RawFactorCache
from step6_multifactor_rotation_signals import (
    load_flags, signal_tradable, map_symbol, sha256_file, write_csv,
)
from step6_style_neutral_multifactor_weights import _industry_mapping, _style_panel

HOLDING_DAYS = 5
EXCLUDED_FACTORS = {"alpha30", "alpha138"}
FACTOR_NAME = "all_raw_factors_equal_weight"


def _json_write(path, value):
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def _load_cache(processed):
    root = Path(processed) / "factor_raw"
    pointer = json.loads((root / "latest.json").read_text(encoding="utf-8"))
    fingerprint = pointer.get("fingerprint", "")
    if len(fingerprint) != 64 or any(c not in "0123456789abcdef" for c in fingerprint):
        raise ValueError("原始缓存指针无效")
    manifest = json.loads((root / fingerprint / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("complete") is not True or manifest["metadata"]["fingerprint"] != fingerprint:
        raise ValueError("原始缓存未完成或版本不匹配")
    return RawFactorCache(processed, manifest["metadata"], manifest["shape"],
                          manifest["horizons"], _readonly=True)


def _validate_axes(cache, processed, dates, stocks):
    """Validate data identity without decompressing or hashing the full panel."""
    if cache.shape != (len(dates), len(stocks)) or len(set(stocks)) != len(stocks):
        raise ValueError("原始缓存与股票/日期轴形状不一致")
    axis = pd.DatetimeIndex(pd.to_datetime(dates))
    if axis.hasnans or not axis.is_unique or not axis.is_monotonic_increasing:
        raise ValueError("日期轴无效、重复或未按时间升序")
    specs = {entry["name"]: entry for entry in cache.metadata["identity"].get("inputs", [])}
    for name in ("dates.npy", "stocks.npy", "panel.npz"):
        path = Path(processed) / name
        spec = specs.get(name, {})
        if path.stat().st_size != spec.get("size"):
            raise ValueError(f"{name} 与原始缓存的数据版本不一致")
        if name.endswith(".npy"):
            if sha256_file(path) != spec.get("sha256"):
                raise ValueError(f"{name} 的轴身份与原始缓存不一致")
        else:
            with zipfile.ZipFile(path) as archive:
                actual = [{"name": item.filename, "size": item.file_size, "crc32": item.CRC}
                          for item in archive.infolist()]
            if actual != spec.get("members"):
                raise ValueError("面板成员与原始缓存不一致，请不要混用数据批次")


def historical_directions(ic, signal_index, lookback, lag, min_days):
    """Match the existing raw pipeline's half-open historical IC window."""
    end = max(0, int(signal_index) - lag)
    start = max(0, end - lookback)
    block = ic[start:end]
    finite = np.isfinite(block)
    counts = finite.sum(axis=0)
    means = np.full(ic.shape[1], np.nan)
    np.divide(np.where(finite, block, 0.0).sum(axis=0), counts,
              out=means, where=counts > 0)
    usable = (counts >= min_days) & np.isfinite(means) & (means != 0)
    directions = np.where(usable, np.sign(np.nan_to_num(means)), 0.0)
    return directions, means, counts, start, end


def compose_equal_weight(raw, base, directions, min_coverage=0.5):
    """raw=(factor, stock); missing/constant contributions are zero, divisor F."""
    raw = np.asarray(raw, dtype=np.float64)
    directions = np.asarray(directions, dtype=np.float64)
    if (raw.ndim != 2 or raw.shape[0] == 0 or directions.shape != (raw.shape[0],)
            or np.shape(base) != (raw.shape[1],)
            or not np.isin(directions, [-1.0, 1.0]).all()):
        raise ValueError("因子矩阵、样本或方向无效；全部因子必须有历史方向")
    finite = np.isfinite(raw)
    coverage = finite.sum(axis=0) / float(raw.shape[0])
    sample = np.asarray(base, dtype=bool) & (coverage >= min_coverage)
    score = np.full(raw.shape[1], np.nan)
    total = np.zeros(raw.shape[1])
    diagnostics = []
    for j, values in enumerate(raw):
        observed = sample & finite[j]
        count = int(observed.sum())
        status = "too_few_values"
        if count >= 2:
            x = values[observed]
            # A positive rescaling leaves zscore unchanged and avoids x*x overflow.
            scale = float(np.max(np.abs(x)))
            scaled = x / scale if scale > 0 else x
            centered = scaled - float(scaled.mean())
            std = float(np.std(scaled, ddof=0))
            if np.isfinite(std) and std > 0:
                total[observed] += directions[j] * centered / std
                status = "ok"
            else:
                status = "constant"
        diagnostics.append({"finite_stocks": count, "status": status})
    score[sample] = total[sample] / raw.shape[0]
    return score, sample, coverage, diagnostics


def _sample_matrix(cache, factors, indices, stocks, work_dir):
    """Load each compressed full-history factor once; retain signal dates only.

    The ~2.26GB default scratch file fits below FAT32's per-file limit. It is
    resumable and identified by the full cache fingerprint, factor order and axes.
    """
    identity = {"schema_version": 1, "raw_cache_fingerprint": cache.metadata["fingerprint"],
                "factors": factors, "indices": [int(i) for i in indices],
                "stocks_sha256": hashlib.sha256("\n".join(stocks).encode()).hexdigest(),
                "shape": [len(factors), len(indices), len(stocks)], "dtype": "float64"}
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    work_dir.mkdir(parents=True, exist_ok=True)
    path = work_dir / f"all_equal_samples_{key}.npy"
    state_path = path.with_suffix(".json")
    if path.exists() != state_path.exists():
        raise ValueError(f"工作缓存缺少数据或清单，请换一个 --work-dir：{path}")
    if path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if state.get("identity") != identity:
            raise ValueError("工作缓存身份不匹配")
        completed = state.get("completed_factors")
        if (not isinstance(completed, list) or completed != factors[:len(completed)]):
            raise ValueError("工作缓存进度损坏")
        matrix = np.lib.format.open_memmap(path, mode="r+")
        if matrix.shape != tuple(identity["shape"]) or matrix.dtype != np.float64:
            raise ValueError("工作缓存形状或类型不匹配")
    else:
        needed = int(np.prod(identity["shape"])) * 8
        if shutil.disk_usage(work_dir).free < needed + 16 * 1024 * 1024:
            raise OSError(f"工作目录可用空间不足，需要约{needed / 1e9:.2f} GB：{work_dir}")
        print(f"准备调仓日工作矩阵 {needed / 1e9:.2f} GB：{path}", flush=True)
        matrix = np.lib.format.open_memmap(path, mode="w+", dtype=np.float64,
                                           shape=tuple(identity["shape"]))
        completed = []
        _json_write(state_path, {"identity": identity, "completed_factors": completed})
    print(f"原始因子工作缓存：已完成 {len(completed)}/{len(factors)}", flush=True)
    for j in range(len(completed), len(factors)):
        values = cache.load_factor(factors[j])
        if values.shape != cache.shape:
            raise ValueError(f"{factors[j]} 形状不一致")
        matrix[j] = values[indices]
        del values
        matrix.flush()
        completed.append(factors[j])
        _json_write(state_path, {"identity": identity, "completed_factors": completed})
        print(f"读取原始缓存 {j + 1}/{len(factors)}：{factors[j]}", flush=True)
    return matrix


def _reference(cache, dates, columns, folder):
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("raw_cache_fingerprint") != cache.metadata["fingerprint"]:
        raise ValueError("四步模型与当前原始缓存版本不同，不能对齐样本")
    factors = manifest.get("factor_names")
    expected = [name for name in columns if name not in EXCLUDED_FACTORS]
    if factors != expected or manifest.get("factor_count") != len(expected):
        raise ValueError("四步模型因子池与当前全部可用因子不一致")
    if manifest.get("holding_days") != HOLDING_DAYS or manifest.get("min_coverage") != 0.5:
        raise ValueError("参考模型持有期或覆盖阈值不符合当前对照")
    frame = pd.read_csv(folder / "schedules.csv")
    axis = {str(day)[:10]: i for i, day in enumerate(dates)}
    indices = []
    for row in frame.to_dict("records"):
        t = axis.get(row["signal_date"], -1)
        if t < 0 or t + 6 >= len(dates):
            raise ValueError("参考调仓日期不在面板中或缺少T+6")
        wanted = [str(dates[t + offset])[:10] for offset in (1, 5, 6)]
        if [row["entry_date"], row["exit_order_date"], row["exit_date"]] != wanted:
            raise ValueError("参考调仓端点不符合T+1开盘、T+5清仓、T+6观察日")
        indices.append(t)
    if not indices or np.any(np.diff(indices) != HOLDING_DAYS):
        raise ValueError("参考调仓序列必须连续且每五个交易日一期")
    return factors, frame, np.asarray(indices, dtype=int), manifest


def _write_flags(output, targets, schedules, flags):
    columns = ["date", "symbol", "is_suspended", "is_st", "limit_status",
               "is_open_limit", "listed_trading_days"]
    entries = pd.DataFrame(targets)[["entry_date", "symbol", "local_symbol"]].rename(
        columns={"entry_date": "date"})
    symbol_map = {row["local_symbol"]: row["symbol"] for row in targets}
    exits = pd.DataFrame([
        {"date": day, "local_symbol": name, "symbol": symbol_map[name]}
        for day in sorted({row["exit_order_date"] for row in schedules})
        for name in sorted(symbol_map)
    ])
    result = {}
    for phase, keys in (("entry", entries), ("exit", exits)):
        merged = keys.merge(flags, left_on=["date", "local_symbol"],
                            right_on=["trade_date", "ts_code"], how="left", validate="many_to_one")
        for field, default in (("is_suspended", 1), ("is_st", 1), ("limit_status", 9),
                               ("is_open_limit", 1), ("listed_trading_days", -1)):
            merged[field] = merged[field].fillna(default).astype(int)
        filename = f"{phase}_flags.csv"
        write_csv(output / filename, merged[columns].to_dict("records"), columns)
        result[phase] = {"file": filename, "rows": len(merged),
                         "sha256": sha256_file(output / filename)}
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-dir", type=Path,
                        default=Path(OUTPUT) / "style_neutral_multifactor" / "weights")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--work-dir", type=Path, default=Path(os.environ.get(
        "GTJA_WORK_DIR", str(Path(tempfile.gettempdir()) / "gtja191_work"))))
    parser.add_argument("--start", default="2021-01-01")
    parser.add_argument("--end", default="2026-08-31")
    parser.add_argument("--top-n", type=int, default=400)
    parser.add_argument("--candidate-n", type=int, default=None,
                        help="默认等于top-n，保持旧信号实际行为；显式增加才允许SDK缺价顺延")
    parser.add_argument("--ic-lookback", type=int, default=732)
    parser.add_argument("--ic-lag", type=int, default=5)
    parser.add_argument("--direction-days", type=int, default=60)
    parser.add_argument("--min-ic-days", type=int, default=20)
    parser.add_argument("--max-periods", type=int, default=None)
    args = parser.parse_args(argv)
    if args.output_dir is None:
        args.output_dir = Path(OUTPUT) / "goldminer_multifactor" / f"signals_all_raw_equal_weight_top{args.top_n}"
    args.candidate_n = args.top_n if args.candidate_n is None else args.candidate_n
    if (args.top_n < 1 or args.candidate_n < args.top_n or args.ic_lookback < 1
            or args.ic_lag < HOLDING_DAYS or args.min_ic_days < 1
            or args.direction_days < 5 or args.direction_days % 5
            or (args.max_periods is not None and args.max_periods < 1)):
        parser.error("参数无效；方向更新间隔须为5的倍数，IC至少滞后5日")
    if args.output_dir.exists():
        raise SystemExit(f"输出目录已存在，请指定新的 --output-dir：{args.output_dir}")
    cache = _load_cache(DATA_PROCESSED)
    dates = np.load(Path(DATA_PROCESSED) / "dates.npy", allow_pickle=True)
    stocks = np.load(Path(DATA_PROCESSED) / "stocks.npy", allow_pickle=True).astype(str)
    _validate_axes(cache, DATA_PROCESSED, dates, stocks)
    columns = json.loads(cache.load_artifact("daily_ic_columns.json").read_text(encoding="utf-8"))
    factors, reference, reference_indices, reference_manifest = _reference(
        cache, dates, columns, args.reference_dir)
    if any(not name.endswith((".SH", ".SZ")) for name in stocks):
        raise ValueError("股票轴仍含非沪深股票，请先完成剔除北交所的数据版本")
    positions = [p for p, t in enumerate(reference_indices)
                 if pd.Timestamp(str(dates[t])[:10]) >= pd.Timestamp(args.start)
                 and pd.Timestamp(str(dates[t + 6])[:10]) <= pd.Timestamp(args.end)]
    if args.max_periods is not None:
        positions = positions[:args.max_periods]
    if not positions:
        raise ValueError("指定区间内没有完整参考周期")
    indices = reference_indices[positions]
    selected = reference.iloc[positions].to_dict("records")
    daily_ic = np.load(cache.load_artifact("ic_h5.npy"), allow_pickle=False)
    if daily_ic.shape != (len(dates), len(columns)):
        raise ValueError("IC与日期/因子轴不一致")
    daily_ic = daily_ic[:, [columns.index(name) for name in factors]]
    direction_rows, direction_by_boundary = [], {}
    step = args.direction_days // HOLDING_DAYS
    for p in positions:
        boundary = (p // step) * step
        if boundary in direction_by_boundary:
            continue
        t = reference_indices[boundary]
        sign, means, counts, start, end = historical_directions(
            daily_ic, t, args.ic_lookback, args.ic_lag, args.min_ic_days)
        bad = [factors[j] for j in np.flatnonzero(sign == 0)]
        if bad:
            raise ValueError(f"{str(dates[t])[:10]} 无法用历史IC确定全部因子方向：{bad}")
        direction_by_boundary[boundary] = sign
        for j, name in enumerate(factors):
            direction_rows.append({"direction_date": str(dates[t])[:10], "factor": name,
                                   "ic_mean": float(means[j]), "ic_days": int(counts[j]),
                                   "direction": int(sign[j]), "factor_weight": float(sign[j] / len(factors)),
                                   "ic_start": str(dates[start])[:10],
                                   "ic_last_signal_date": str(dates[end - 1])[:10]})

    # Reserve a writable destination before expensive I/O; publish only a full set.
    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix=f".{args.output_dir.name}.pending_",
                                   dir=args.output_dir.parent))
    print(f"临时输出：{output}；成功后发布到 {args.output_dir}", flush=True)
    needed = {row[key] for row in selected for key in
              ("signal_date", "entry_date", "exit_order_date")}
    flags, by_date = load_flags(Path(DATA_RAW) / "stock_flags.parquet", needed)
    with np.load(Path(DATA_PROCESSED) / "panel.npz") as panel:
        panel_data = {key: panel[key] for key in
                      ("quote_close", "quote_valid", "ipo_eligible", "circ_mv")}
    eligible = panel_data["quote_valid"] & panel_data["ipo_eligible"]
    industry, _ = _industry_mapping(stocks)
    print("计算参考模型所用的风格有效性掩码（不做因子中性化）…", flush=True)
    styles = _style_panel(panel_data, eligible)
    bases = eligible[indices] & (industry[None, :] >= 0) & np.isfinite(styles[:, indices]).all(axis=0)
    del styles, panel_data, eligible
    for j, row in enumerate(selected):
        bases[j] &= np.isin(stocks, list(signal_tradable(by_date, row["signal_date"])))
    raw = _sample_matrix(cache, factors, indices, stocks, args.work_dir)
    targets, schedules, sample_rows, factor_rows = [], [], [], []
    for j, (p, row) in enumerate(zip(positions, selected)):
        score, sample, coverage, diagnostics = compose_equal_weight(
            raw[:, j, :], bases[j], direction_by_boundary[(p // step) * step])
        if not any(d["status"] == "ok" for d in diagnostics):
            raise ValueError(f"{row['signal_date']} 所有因子截面均不可用，停止生成")
        if sample.sum() < args.candidate_n:
            raise ValueError(f"{row['signal_date']} 对齐样本仅{sample.sum()}只，少于候选数；不跳过周期")
        valid = np.flatnonzero(sample)
        order = valid[np.argsort(-score[valid], kind="stable")][:args.candidate_n]
        schedule = {key: row[key] for key in
                    ("period_id", "signal_date", "entry_date", "exit_order_date", "exit_date")}
        schedule.update(target_count=args.top_n, candidate_count=len(order), factor=FACTOR_NAME)
        schedules.append(schedule)
        for rank, index in enumerate(order, 1):
            targets.append({"period_id": row["period_id"], "signal_date": row["signal_date"],
                            "entry_date": row["entry_date"], "exit_date": row["exit_date"],
                            "local_symbol": stocks[index], "symbol": map_symbol(stocks[index]),
                            "factor": FACTOR_NAME, "factor_value": float(score[index]),
                            "rank": rank, "weight": 1.0 / args.top_n,
                            "coverage": float(coverage[index])})
        digest = hashlib.sha256("\n".join(stocks[sample]).encode()).hexdigest()
        sample_rows.append({"period_id": row["period_id"], "signal_date": row["signal_date"],
                            "base_stocks": int(bases[j].sum()), "sample_stocks": int(sample.sum()),
                            "sample_symbols_sha256": digest,
                            "constant_or_unavailable_factors": sum(d["status"] != "ok" for d in diagnostics)})
        factor_rows.extend(dict(signal_date=row["signal_date"], factor=name, **d)
                           for name, d in zip(factors, diagnostics))
        print(f"{j + 1}/{len(selected)} {row['signal_date']} 样本{sample.sum()}只，持仓{args.top_n}只", flush=True)

    calendar = [{"date": str(dates[t])[:10]} for t in range(indices[0], indices[-1] + 7)]
    tables = {"schedules.csv": schedules, "targets.csv": targets, "calendar.csv": calendar,
              "factor_directions.csv": direction_rows, "sample_diagnostics.csv": sample_rows,
              "factor_diagnostics.csv": factor_rows}
    files = {}
    for filename, rows in tables.items():
        write_csv(output / filename, rows, list(rows[0]))
        files[filename] = {"rows": len(rows), "sha256": sha256_file(output / filename)}
    flag_meta = _write_flags(output, targets, schedules, flags)
    manifest = {"schema_version": 1, "created_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
                "factor": FACTOR_NAME, "factor_representation": "raw_factor",
                "factor_cache_fingerprint": cache.metadata["fingerprint"],
                "factor_names": factors, "n_factors": len(factors),
                "excluded_factors": sorted(EXCLUDED_FACTORS), "neutralization": "skipped",
                "factor_transform": "finite raw zscore, historical-IC sign, fixed 1/F factor weight",
                "missing_factor_rule": "zero standardized contribution; fixed divisor F; no per-stock reweighting",
                "constant_factor_rule": "zero contribution with diagnostics; no silent factor removal",
                "undefined_ic_direction_rule": "error; never use future IC or silently drop factors",
                "min_coverage": reference_manifest["min_coverage"],
                "sample_alignment": "reference signal dates; current quotes/IPO/flags/industry/style validity and raw coverage>=0.5",
                "sample_uses_future_returns": False,
                "comparison_limit": "factor pool and eligible universe aligned; factor transform, direction estimation and portfolio constraints still differ",
                "reference_manifest_sha256": sha256_file(args.reference_dir / "manifest.json"),
                "reference_schedules_sha256": sha256_file(args.reference_dir / "schedules.csv"),
                "generator_sha256": sha256_file(Path(__file__)),
                "industry_file_sha256": sha256_file(Path(DATA_RAW) / "申万一级行业分类_最新版.csv"),
                "top_n": args.top_n, "candidate_n": args.candidate_n,
                "holding_period_days": 5, "rebalance_days": 5, "frequency": "1d",
                "execution": "next_open_to_exit_order_close", "exclude_exchanges": ["BJSE"],
                "ic_lookback_days": args.ic_lookback, "ic_lag_days": args.ic_lag,
                "direction_update_days": args.direction_days, "min_ic_days": args.min_ic_days,
                "requested_start_date": args.start, "requested_end_date": args.end,
                "first_signal_date": schedules[0]["signal_date"],
                "first_entry_date": schedules[0]["entry_date"],
                "last_signal_date": schedules[-1]["signal_date"],
                "last_exit_date": schedules[-1]["exit_date"],
                "period_count": len(schedules), "target_row_count": len(targets),
                "calendar_row_count": len(calendar), "flags": flag_meta, "files": files}
    _json_write(output / "manifest.json", manifest)
    if args.output_dir.exists():
        raise FileExistsError(f"目标目录已被其他运行创建；完整结果保存在 {output}")
    output.rename(args.output_dir)
    print(f"交易信号已保存：{args.output_dir}\n周期{len(schedules)}，因子{len(factors)}，候选行{len(targets)}", flush=True)


if __name__ == "__main__":
    main()
