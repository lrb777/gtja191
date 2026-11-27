# coding: utf-8
"""Unified fixed/rotating factor signal generator aligned to a reference run.

Modes:
  fixed  --factor alpha159
  rotate --n-factors 1
  rotate --n-factors 1 --ic-ranking linear
  rotate --n-factors 1 --ic-ranking linear --min-abs-icir 0.4
  rotate --n-factors 5 --max-correlation 0.7
  rotate --n-factors 5 --ic-ranking linear --min-abs-icir 0.4 --max-correlation 0.7
  rotate --n-factors 5 --ic-ranking icir --max-correlation 1.0
  rotate --n-factors 5 --ic-ranking icir --min-abs-icir 0.4 --max-correlation 0.7
  rotate --n-factors 189 --max-correlation 1.0

All modes use the reference schedules and stock sample construction.  Factor
directions are re-estimated at every reference factor-rotation date from mature
historical five-day IC.  For rotating multi-factor runs, max-correlation=0.7
reuses the source run's already completed correlation-filtered selection;
max-correlation=1.0 selects the top-N factors by the chosen ranking without a correlation
filter. When the ranking or an ICIR threshold changes, the generator
applies the correlation filter again in the new ranking order, using the
reference run's cached daily correlations.
Linear ranking increases the weights of recent mature IC observations in the
same lookback window and keeps the unweighted mean IC for the trade direction.
An optional absolute ICIR threshold filters candidates in that same window
before ranking them.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from config.settings import DATA_PROCESSED, DATA_RAW, OUTPUT
from src.strategy import pandas_factor_correlation
from src.strategy.rolling_factor_correlation import rank_candidates, select_uncorrelated
from src.strategy.style_neutral_model import _industry_mapping, _style_panel
from step6_all_factors_equal_weight_signals import (
    _json_write, _load_cache, _validate_axes, _write_flags, compose_equal_weight,
)
from step6_multifactor_rotation_signals import (
    load_flags, map_symbol, sha256_file, signal_tradable, write_csv,
)

HOLDING_DAYS = 5
EXCLUDED_FACTORS = {"alpha30", "alpha138"}
REFERENCE = Path(OUTPUT) / "goldminer_multifactor" / "signals_rolling_corr1250_rotate60_abs0p7_top400_pandas"


def read_reference_table(reference, manifest, filename):
    path = reference / filename
    spec = manifest["files"][filename]
    if sha256_file(path) != spec["sha256"]:
        raise ValueError(f"参考信号文件校验失败：{filename}")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != spec["rows"] or not rows:
        raise ValueError(f"参考信号文件行数无效：{filename}")
    return rows


def _ranking_suffix(args):
    suffix = {"mean": "", "linear": "_iclinear", "icir": "_icirrank"}[args.ic_ranking]
    if args.min_abs_icir is not None:
        threshold = format(args.min_abs_icir, ".12g").replace(".", "p")
        suffix += f"_icirmin{threshold}"
    return suffix


def _output_name(args):
    if args.mode == "fixed":
        return f"signals_fixed_{args.factor}_aligned_top{args.top_n}"
    name = (f"signals_rotate_top{args.n_factors}_corr"
            f"{format(args.max_correlation, '.12g').replace('.', 'p')}_aligned_top{args.top_n}"
            if args.n_factors > 1 else f"signals_rotate_top1_aligned_top{args.top_n}")
    return name + _ranking_suffix(args)


def _rank_signal_candidates(ic, factor_names, t, *, lookback, min_ic_days, ranking, min_abs_icir=None):
    ranked, _ = rank_candidates(ic, factor_names, t, lookback=lookback,
                                holding_days=HOLDING_DAYS, min_ic_days=min_ic_days)
    if not ranked or (ranking == "mean" and min_abs_icir is None):
        return ranked

    # Signal-date ICs through t-5 are observable after the rotation-day close.
    history = np.asarray(ic[t - lookback:t - HOLDING_DAYS + 1], dtype=np.float64)
    finite = np.isfinite(history)
    columns = {name: j for j, name in enumerate(factor_names)}

    if ranking == "icir" or min_abs_icir is not None:
        minimum = 0.0 if min_abs_icir is None else min_abs_icir
        eligible = []
        for row in ranked:
            j = columns[row["factor"]]
            observed = history[finite[:, j], j]
            if np.ptp(observed) == 0:
                continue
            std = float(observed.std(ddof=0))
            if not np.isfinite(std) or std <= 0:
                continue
            icir = row["ic_mean"] / std
            if np.isfinite(icir) and abs(icir) >= minimum:
                row["icir"] = icir
                eligible.append(row)
        ranked = eligible
    if ranking == "icir":
        ranked.sort(key=lambda row: (-abs(row["icir"]), row["factor"]))
        return ranked
    if ranking == "mean" or not ranked:
        return ranked

    weights = np.arange(1, len(history) + 1, dtype=np.float64)
    weighted_sum = np.where(finite, history, 0.0).T @ weights
    observed_weight = finite.T @ weights
    for row in ranked:
        j = columns[row["factor"]]
        row["ic_weighted_mean"] = float(weighted_sum[j] / observed_weight[j])
    ranked.sort(key=lambda row: (-abs(row["ic_weighted_mean"]), row["factor"]))
    return ranked


def _source_selections(reference, source, n_factors, threshold):
    if abs(float(source["correlation_threshold"]) - threshold) > 1e-12:
        raise ValueError(
            f"源信号相关性阈值是 {source['correlation_threshold']}，"
            f"当前请求 {threshold}；除 1.0 外不能复用源筛选结果")
    rows = read_reference_table(reference, source, "factor_selection.csv")
    grouped = {}
    for row in rows:
        grouped.setdefault(row["rotation_date"], []).append(row)
    result = {}
    for day, items in grouped.items():
        items.sort(key=lambda row: int(row["selection_order"]))
        if len(items) < n_factors:
            raise ValueError(f"{day} 源信号只有 {len(items)} 个入选因子，少于 {n_factors}")
        selected = []
        for order, item in enumerate(items[:n_factors], 1):
            selected.append({
                "rotation_date": day, "selection_order": order,
                "factor": item["factor"], "ic_mean": float(item["ic_mean"]),
                "ic_days": int(item["ic_days"]), "direction": int(item["direction"]),
            })
        result[day] = selected
    return result


def _rerank_correlated_signals(args, source, ic, factor_pool, date_index, samples, eligible):
    fingerprint = source["correlation_cache_fingerprint"]
    if len(fingerprint) != 64 or any(c not in "0123456789abcdef" for c in fingerprint):
        raise ValueError("参考信号中的相关性缓存指纹无效")
    folder = Path(DATA_PROCESSED) / "factor_corr_daily"
    cache_manifest = folder / fingerprint / "manifest.json"
    if not cache_manifest.is_file():
        raise FileNotFoundError(f"缺少参考信号的每日相关性缓存：{cache_manifest}")
    saved = json.loads(cache_manifest.read_text(encoding="utf-8"))
    identity = saved["identity"]
    inputs = identity["inputs"]
    run_identity = source["run_identity"]
    if (saved["fingerprint"] != fingerprint
            or identity["algorithm"] != "pandas_daily_spearman_matrix_v1"
            or set(identity["factor_names"]) != set(factor_pool)
            or identity["eligible_sha256"] != hashlib.sha256(eligible.tobytes(order="C")).hexdigest()
            or any(inputs[name] != run_identity[name]
                   for name in ("raw_cache_fingerprint", "dates_sha256", "stocks_sha256"))):
        raise ValueError("每日相关性缓存与参考信号的因子、日期或股票池不一致")
    current_env = {"numpy": np.__version__, "pandas": pandas_factor_correlation.pd.__version__}
    if identity["environment"] != current_env:
        raise ValueError(f"请使用参考缓存的 NumPy / pandas 版本：{identity['environment']}")
    if (sha256_file(Path(pandas_factor_correlation.__file__)) != identity["algorithm_source_sha256"]
            or sha256_file(Path(pandas_factor_correlation.reference.__file__)) != identity["shared_source_sha256"]):
        raise ValueError("每日相关性缓存由不同版本的相关性代码生成")

    def missing_factor_data(_):
        raise ValueError(f"参考相关性缓存缺少日矩阵，请先补全缓存：{cache_manifest.parent}")

    result = {}
    lookback, min_corr_days = int(source["lookback_days"]), int(source["min_corr_days"])
    with pandas_factor_correlation.PandasDailyCorrelationCache(
            folder, inputs, missing_factor_data, eligible,
            factor_names=identity["factor_names"], min_stocks=identity["min_stocks"]) as corr:
        if corr.fingerprint != fingerprint:
            raise ValueError("参考信号与每日相关性缓存指纹不一致")
        for rotation in dict.fromkeys(r["rotation_date"] for r in samples):
            t = date_index[rotation]
            ranked = _rank_signal_candidates(
                ic, factor_pool, t, lookback=lookback, min_ic_days=int(source["min_ic_days"]),
                ranking=args.ic_ranking, min_abs_icir=args.min_abs_icir)
            corr.prepare_window(t - lookback, t, min_days=min_corr_days)
            selected, _, _ = select_uncorrelated(
                ranked, lambda a, b: corr.mean_abs(a, b, t - lookback, t, min_days=min_corr_days),
                threshold=args.max_correlation)
            if len(selected) < args.n_factors:
                raise ValueError(f"{rotation} 经 ICIR 门槛和相关性筛选后只有 {len(selected)} 个因子，"
                                 f"目标 {args.n_factors} 个")
            result[rotation] = selected[:args.n_factors]
            print(f"{rotation} 重筛因子：{', '.join(row['factor'] for row in result[rotation])}", flush=True)
    return result


def build(args):
    source_dir = args.reference_dir.resolve()
    source = json.loads((source_dir / "manifest.json").read_text(encoding="utf-8"))
    if source.get("complete") is not True or source.get("holding_period_days") != HOLDING_DAYS:
        raise ValueError("参考信号须是已完成的五日持仓信号")
    source_identity = source["run_identity"]
    lookback = int(source["lookback_days"])
    min_ic_days = int(source["min_ic_days"])
    source_top_n = int(source["top_n"])
    source_candidate_n = int(source["candidate_n"])

    schedules = read_reference_table(source_dir, source, "schedules.csv")
    calendar = read_reference_table(source_dir, source, "calendar.csv")
    samples = read_reference_table(source_dir, source, "sample_diagnostics.csv")
    if len(schedules) != len(samples):
        raise ValueError("参考 schedules 与 sample_diagnostics 行数不一致")
    if args.max_periods is not None:
        schedules = schedules[:args.max_periods]
        samples = samples[:args.max_periods]
    if not schedules:
        raise ValueError("参考信号没有调仓期")

    cache = _load_cache(DATA_PROCESSED)
    dates = np.load(DATA_PROCESSED / "dates.npy", allow_pickle=True)
    stocks = np.load(DATA_PROCESSED / "stocks.npy", allow_pickle=True).astype(str)
    _validate_axes(cache, DATA_PROCESSED, dates, stocks)
    if cache.metadata["fingerprint"] != source_identity["raw_cache_fingerprint"]:
        raise ValueError("当前原始缓存与参考信号不是同一版")
    columns = json.loads(cache.load_artifact("daily_ic_columns.json").read_text(encoding="utf-8"))
    factor_pool = [name for name in columns if name not in EXCLUDED_FACTORS]
    if len(factor_pool) != 189:
        raise ValueError(f"当前因子池应为189个，实际 {len(factor_pool)}")
    if args.mode == "fixed" and args.factor not in factor_pool:
        raise ValueError(f"因子不在可用因子池中：{args.factor}")
    if args.mode == "rotate" and args.n_factors < 1:
        raise ValueError("n-factors 必须为正整数")

    ic_path = cache.load_artifact("ic_h5.npy")
    ic = np.load(ic_path, allow_pickle=False)[:, [columns.index(name) for name in factor_pool]]
    date_index = {str(day)[:10]: index for index, day in enumerate(dates)}

    processed = Path(DATA_PROCESSED)
    flags_path = Path(DATA_RAW) / "stock_flags.parquet"
    with np.load(processed / "panel.npz") as stored:
        panel = {name: stored[name] for name in
                 ("quote_open", "quote_close", "quote_valid", "ipo_eligible", "circ_mv")}
    eligible = panel["quote_valid"] & panel["ipo_eligible"]
    use_correlation = args.mode == "rotate" and args.n_factors > 1 and args.max_correlation < 1.0
    rerank_correlation = use_correlation and (args.ic_ranking != "mean" or args.min_abs_icir is not None)
    source_selected = {}
    if rerank_correlation:
        source_selected = _rerank_correlated_signals(args, source, ic, factor_pool, date_index, samples, eligible)
    elif use_correlation:
        source_selected = _source_selections(source_dir, source, args.n_factors, args.max_correlation)
    industry, _ = _industry_mapping(stocks)
    indices = [date_index[row["signal_date"]] for row in schedules]
    styles = _style_panel(panel, eligible)
    bases = eligible[indices] & (industry[None, :] >= 0) & np.isfinite(styles[:, indices]).all(axis=0)
    del styles, panel, eligible
    needed = {row[key] for row in schedules for key in ("signal_date", "entry_date", "exit_order_date")}
    flags, by_date = load_flags(flags_path, needed)

    by_signal = []
    selection_rows = []
    selected_by_rotation = {}
    for row, sample_ref in zip(schedules, samples):
        day = row["signal_date"]
        rotation = sample_ref["rotation_date"]
        if rotation > day:
            raise ValueError(f"{day} 因子方向来自未来日期")
        if rotation not in selected_by_rotation:
            if args.mode == "fixed":
                factor_ic = ic[:, [factor_pool.index(args.factor)]]
                ranked, unavailable = rank_candidates(
                    factor_ic, [args.factor], date_index[rotation], lookback=lookback,
                    holding_days=HOLDING_DAYS, min_ic_days=min_ic_days)
                if not ranked:
                    raise ValueError(f"{rotation} 固定因子没有有效历史 IC")
                selected = [ranked[0]]
            elif args.n_factors == 1 or args.max_correlation >= 1.0:
                ranked = _rank_signal_candidates(
                    ic, factor_pool, date_index[rotation], lookback=lookback,
                    min_ic_days=min_ic_days, ranking=args.ic_ranking, min_abs_icir=args.min_abs_icir)
                if len(ranked) < args.n_factors:
                    if args.min_abs_icir is not None:
                        raise ValueError(f"{rotation} 满足 |ICIR| ≥ {args.min_abs_icir:g} 的因子只有 "
                                         f"{len(ranked)} 个，目标 {args.n_factors} 个")
                    raise ValueError(f"{rotation} 可用因子只有 {len(ranked)} 个，少于 {args.n_factors}")
                selected = ranked[:args.n_factors]
            else:
                selected = source_selected.get(rotation)
                if not selected:
                    raise ValueError(f"{rotation} 源信号没有因子筛选结果")
            selected_by_rotation[rotation] = selected
            for order, item in enumerate(selected, 1):
                record = {
                    "rotation_date": rotation, "selection_order": order,
                    "factor": item["factor"], "ic_mean": float(item["ic_mean"]),
                    "ic_days": int(item["ic_days"]), "direction": int(item["direction"]),
                    "factor_weight": float(item["direction"]) / len(selected),
                }
                if args.ic_ranking == "linear":
                    record["ic_weighted_mean"] = item["ic_weighted_mean"]
                if "icir" in item:
                    record["icir"] = item["icir"]
                selection_rows.append(record)
        by_signal.append(selected_by_rotation[rotation])

    unique_factors = sorted({item["factor"] for row in by_signal for item in row})
    factor_values = {}
    for name in unique_factors:
        values = np.asarray(cache.load_factor(name), dtype=np.float64)
        factor_values[name] = np.asarray(values[indices], dtype=np.float64)
        print(f"已加载因子 {name}", flush=True)

    if args.mode == "fixed":
        signal_name = f"fixed_{args.factor}"
    elif args.n_factors == 1:
        signal_name = "rotate_top1"
    else:
        signal_name = f"rotate_top{args.n_factors}_corr{format(args.max_correlation, '.12g')}"
    signal_name += _ranking_suffix(args)
    targets, output_schedules, output_samples, factor_rows = [], [], [], []
    for position, (row, sample_ref) in enumerate(zip(schedules, samples)):
        day = row["signal_date"]
        current = by_signal[position]
        names = [item["factor"] for item in current]
        directions = np.array([item["direction"] for item in current], dtype=np.float64)
        base = bases[position] & np.isin(stocks, list(signal_tradable(by_date, day)))
        raw = np.stack([factor_values[name][position] for name in names])
        score, sample, coverage, diagnostics = compose_equal_weight(raw, base, directions)
        if not any(item["status"] == "ok" for item in diagnostics):
            raise ValueError(f"{day} 所有因子截面无效")
        if sample.sum() < source_candidate_n:
            raise ValueError(f"{day} 有效股票 {sample.sum()} 只，少于候选数 {source_candidate_n}")
        valid = np.flatnonzero(sample)
        order = valid[np.lexsort((stocks[valid], -score[valid]))][:source_candidate_n]
        schedule = {key: row[key] for key in
                    ("period_id", "signal_date", "entry_date", "exit_order_date", "exit_date")}
        schedule.update(target_count=args.top_n, candidate_count=len(order), factor=signal_name)
        output_schedules.append(schedule)
        for rank, index in enumerate(order, 1):
            targets.append({
                "period_id": row["period_id"], "signal_date": day,
                "entry_date": row["entry_date"], "exit_date": row["exit_date"],
                "local_symbol": stocks[index], "symbol": map_symbol(stocks[index]),
                "factor": signal_name, "factor_value": float(score[index]),
                "rank": rank, "weight": 1.0 / args.top_n, "coverage": float(coverage[index]),
            })
        output_samples.append({
            "period_id": row["period_id"], "signal_date": day, "rotation_date": sample_ref["rotation_date"],
            "n_factors": len(current), "base_stocks": int(base.sum()),
            "sample_stocks": int(sample.sum()),
            "sample_symbols_sha256": hashlib.sha256("\n".join(stocks[sample]).encode()).hexdigest(),
            "constant_or_unavailable_factors": sum(item["status"] != "ok" for item in diagnostics),
        })
        factor_rows.extend({"signal_date": day, "factor": name, **detail}
                           for name, detail in zip(names, diagnostics))
        print(f"{position + 1}/{len(schedules)} {day}: {len(current)}因子，样本{sample.sum()}只，目标{args.top_n}只", flush=True)

    output = args.output_dir or (Path(OUTPUT) / "goldminer_multifactor" / _output_name(args))
    if output.exists():
        raise FileExistsError(f"输出目录已存在：{output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    pending = output.with_name("." + output.name + ".pending")
    if pending.exists():
        raise FileExistsError(f"输出临时目录已存在：{pending}")
    pending.mkdir()
    try:
        tables = {
            "schedules.csv": output_schedules,
            "targets.csv": targets,
            "calendar.csv": calendar,
            "factor_selection.csv": selection_rows,
            "sample_diagnostics.csv": output_samples,
            "factor_diagnostics.csv": factor_rows,
        }
        files = {}
        for filename, rows in tables.items():
            write_csv(pending / filename, rows, list(rows[0]))
            files[filename] = {"rows": len(rows), "sha256": sha256_file(pending / filename)}
        flag_meta = _write_flags(pending, targets, output_schedules, flags)
        for name, spec in flag_meta.items():
            files[f"{name}_flags.csv"] = spec
        manifest = {
            "schema_version": 1, "complete": True,
            "factor": signal_name, "mode": args.mode,
            "fixed_factor": args.factor if args.mode == "fixed" else None,
            "n_factors": 1 if args.mode == "fixed" else args.n_factors,
            "factor_pool": factor_pool, "excluded_factors": sorted(EXCLUDED_FACTORS),
            "factor_representation": "raw_factor",
            "factor_transform": "cross-sectional zscore; directions from mature historical IC",
            "direction_rule": "sign of mature five-day IC mean at each reference rotation date",
            "ic_ranking": args.ic_ranking if args.mode == "rotate" else None,
            "min_abs_icir": args.min_abs_icir,
            "reference_signal_dir": str(source_dir),
            "reference_manifest_sha256": sha256_file(source_dir / "manifest.json"),
            "reference_schedules_sha256": sha256_file(source_dir / "schedules.csv"),
            "reference_factor_selection_sha256": sha256_file(source_dir / "factor_selection.csv"),
            "factor_cache_fingerprint": cache.metadata["fingerprint"],
            "lookback_days": lookback, "min_ic_days": min_ic_days,
            "holding_period_days": HOLDING_DAYS, "rebalance_days": HOLDING_DAYS,
            "top_n": args.top_n, "candidate_n": source_candidate_n,
            "period_count": len(output_schedules), "target_row_count": len(targets),
            "calendar_row_count": len(calendar),
            "first_signal_date": output_schedules[0]["signal_date"],
            "last_signal_date": output_schedules[-1]["signal_date"],
            "correlation_threshold": (None if args.mode == "fixed" or args.n_factors == 1
                                      or args.max_correlation >= 1.0 else args.max_correlation),
            "correlation_cache_fingerprint": (source["correlation_cache_fingerprint"]
                                              if rerank_correlation else None),
            "flags": flag_meta, "files": files,
        }
        _json_write(pending / "manifest.json", manifest)
        pending.rename(output)
    except BaseException:
        shutil.rmtree(pending, ignore_errors=True)
        raise
    print(f"信号已生成：{output}", flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("fixed", "rotate"), required=True)
    parser.add_argument("--factor", default="alpha159",
                        help="固定单因子名称；必须属于189个可用因子")
    parser.add_argument("--n-factors", type=int, default=1)
    parser.add_argument("--ic-ranking", choices=("mean", "linear", "icir"), default="mean",
                        help="按普通 IC 均值、线性加权 IC 均值或 ICIR 的绝对值排名")
    parser.add_argument("--min-abs-icir", type=float,
                        help="只保留绝对 ICIR 达到此值的因子；用同窗口普通 IC 均值除以总体标准差")
    parser.add_argument("--max-correlation", type=float, default=0.7,
                        help="多因子相关性阈值；1.0 表示不做相关性过滤")
    parser.add_argument("--top-n", type=int, default=400)
    parser.add_argument("--max-periods", type=int, default=None)
    parser.add_argument("--reference-dir", type=Path, default=REFERENCE)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    if args.top_n < 1:
        parser.error("top-n 必须为正整数")
    if args.mode == "rotate" and args.n_factors < 1:
        parser.error("n-factors 必须为正整数")
    if args.mode == "fixed":
        args.n_factors = 1
    if not 0 < args.max_correlation <= 1.0:
        parser.error("max-correlation 必须在 (0,1] 内")
    if args.min_abs_icir is not None and (not np.isfinite(args.min_abs_icir) or args.min_abs_icir < 0):
        parser.error("min-abs-icir 必须是有限非负数")
    if (args.ic_ranking != "mean" or args.min_abs_icir is not None) and args.mode != "rotate":
        parser.error("线性加权排名、ICIR 排名和 ICIR 门槛适用于轮动模式")
    if args.max_periods is not None and args.max_periods < 1:
        parser.error("max-periods 必须为正整数")
    build(args)


if __name__ == "__main__":
    main()
