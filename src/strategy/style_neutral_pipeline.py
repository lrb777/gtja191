"""Independent, cached stages for the existing five-day four-step experiment.

This is a structural refactor of the current model, not a correction of its
statistical assumptions or a strict replication of the report's two-day model.
"""
from __future__ import annotations

import argparse
import inspect
import json
import os
from pathlib import Path
import tempfile
import zipfile

import numpy as np
import pandas as pd
import scipy

from . import style_neutral_model as model
from .style_neutral_store import begin_stage, open_stage, sha256_file, canonical_fingerprint
from src.data.panel_utils import build_forward_returns


def _code(*functions):
    return canonical_fingerprint({f.__name__: inspect.getsource(f) for f in functions})


def _environment():
    return {"numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__}


def _input_files():
    processed, raw = Path(model.DATA_PROCESSED), Path(model.DATA_RAW)
    with zipfile.ZipFile(processed / "panel.npz") as archive:
        panel = [{"name": x.filename, "size": x.file_size, "crc": x.CRC}
                 for x in archive.infolist()]
    return {"dates": sha256_file(processed / "dates.npy"),
            "stocks": sha256_file(processed / "stocks.npy"), "panel_members": panel,
            "flags": sha256_file(raw / "stock_flags.parquet"),
            "industry": sha256_file(raw / "申万一级行业分类_最新版.csv")}


def _day(value):
    return str(value)[:10]


def _selected_indices(dates, history_start, start, end, max_periods):
    axis = pd.DatetimeIndex(pd.to_datetime(dates))
    if axis.hasnans or not axis.is_unique or not axis.is_monotonic_increasing:
        raise ValueError("日期轴必须有效、唯一且升序")
    h = model.HOLDING_DAYS
    prior = np.flatnonzero(axis >= pd.Timestamp(history_start))
    forecast = np.flatnonzero(axis >= pd.Timestamp(start))
    final = np.flatnonzero(axis <= pd.Timestamp(end))
    if not len(prior) or not len(forecast) or not len(final) or prior[0] > forecast[0]:
        raise ValueError("历史起点、预测起点或结束日期无效")
    first = int(forecast[0])
    aligned = first - ((first - int(prior[0])) // h) * h
    indices = np.arange(aligned, int(final[-1]) - h, h, dtype=int)
    targets = indices[indices >= first]
    if max_periods is not None:
        if max_periods < 1:
            raise ValueError("max_periods必须为正整数")
        targets = targets[:max_periods]
    if not len(targets):
        raise ValueError("没有含T+6观察日的完整预测周期")
    return indices[indices <= targets[-1]], targets


def _flags_frame(path):
    return pd.read_csv(path, dtype={"trade_date": str, "ts_code": str})


def step1_exposures(output_dir, work_dir, *, history_start="2015-01-01",
                    start="2021-01-04", end="2026-08-31", max_periods=None, resume=False):
    cache = model._load_raw_cache()
    processed = Path(model.DATA_PROCESSED)
    dates = np.load(processed / "dates.npy", allow_pickle=True)
    stocks = np.load(processed / "stocks.npy", allow_pickle=True).astype(str)
    if cache.shape != (len(dates), len(stocks)):
        raise ValueError("原始因子缓存与日期/股票轴形状不一致")
    columns = json.loads(cache.load_artifact("daily_ic_columns.json").read_text(encoding="utf-8"))
    factors = [name for name in columns if name not in model.EXCLUDED_FACTORS]
    if not factors:
        raise ValueError("没有可用原始因子")
    indices, targets = _selected_indices(dates, history_start, start, end, max_periods)
    source_files = _input_files()
    identity = {"behavior": "current_five_day_model_v1", "raw_cache_fingerprint": cache.metadata["fingerprint"],
                "source_files": source_files, "factors": factors, "holding_days": model.HOLDING_DAYS,
                "min_coverage": model.MIN_COVERAGE, "styles": list(model.STYLE_NAMES),
                "history_start": history_start, "start": start, "end": end, "max_periods": max_periods,
                "environment": _environment(),
                "code": _code(step1_exposures, _selected_indices, model._factor_exposure,
                              model._design, model._style_panel, model._zscore_rows,
                              model._industry_mapping, model._dummy_matrix)}
    state = begin_stage(output_dir, "exposures", identity, resume=resume)
    if state.complete:
        print(f"复用第一步：{state.root}", flush=True)
        return state.root
    with np.load(processed / "panel.npz") as archive:
        panel = {key: archive[key] for key in ("quote_close", "quote_valid", "ipo_eligible", "circ_mv")}
    eligible = panel["quote_valid"] & panel["ipo_eligible"]
    industry, count = model._industry_mapping(stocks)
    dummy = model._dummy_matrix(industry, count)
    style_z = model._style_panel(panel, eligible)
    target_set = set(targets.tolist())
    records = [{"index": int(t), "date": _day(dates[t]),
                "label_end_date": _day(dates[t + model.HOLDING_DAYS]),
                "entry_date": _day(dates[t + 1]),
                "exit_order_date": _day(dates[t + model.HOLDING_DAYS]),
                "exit_date": _day(dates[t + model.HOLDING_DAYS + 1]),
                "is_target": int(t in target_set)} for t in indices]
    needed = {row[key] for row in records for key in ("date", "entry_date", "exit_order_date")}
    flags = model._flag_source(needed)
    flags["trade_date"] = pd.to_datetime(flags["trade_date"]).dt.strftime("%Y-%m-%d")
    tradeable = {}
    for day, group in flags.groupby("trade_date"):
        blocked = ((group["is_suspended"].fillna(1).astype(int) != 0)
                   | (group["is_st"].fillna(1).astype(int) != 0)
                   | pd.to_numeric(group["limit_status"], errors="coerce").isna()
                   | pd.to_numeric(group["limit_status"], errors="coerce").isin([2, 3, 5, 6]))
        tradeable[day] = set(group.loc[~blocked, "ts_code"])
    state.write_npz("context.npz", dates=np.array([_day(x) for x in dates]), stocks=stocks,
                    industry=industry, dummy=dummy, indices=indices, target_indices=targets)
    state.write_csv("dates.csv", records, list(records[0]))
    state.write_csv("flags.csv", flags.to_dict("records"), list(flags.columns))
    # Each work file is one factor on sampled dates, never the 23GB full panel.
    work_identity = {"raw_cache_fingerprint": cache.metadata["fingerprint"], "factors": factors,
                     "indices": indices.tolist(), "axes": [source_files["dates"], source_files["stocks"]]}
    work = begin_stage(Path(work_dir) / canonical_fingerprint(work_identity),
                       "sampled_raw", work_identity, resume=True)
    for j, name in enumerate(factors):
        relative = f"factors/{name}.npy"
        if relative not in work.manifest["files"]:
            values = cache.load_factor(name)
            if values.shape != cache.shape:
                raise ValueError(f"{name} 原始矩阵形状不一致")
            work.write_npy(relative, values[indices])
            del values
        if (j + 1) % 10 == 0 or j + 1 == len(factors):
            print(f"第一步读取缓存 {j + 1}/{len(factors)}", flush=True)
    if not work.complete:
        work.mark_complete({"factor_count": len(factors)})
    factor_files = [np.load(work.path_for(f"factors/{name}.npy"), mmap_mode="r", allow_pickle=False)
                    for name in factors]
    # _factor_exposure needs a factor/date/stock source; one sampled date is enough.
    diagnostic_rows = []
    for position, (t, row) in enumerate(zip(indices, records)):
        relative = f"exposures/{row['date']}.npz"
        if relative in state.manifest["files"]:
            saved = state.read_npz(relative)
            diagnostic_rows.append({"date": row["date"], "sample_stocks": int(saved["base"].sum()),
                                    "exposure_valid": int(saved["exposure_valid"])})
            continue
        base = (eligible[t] & np.isin(stocks, list(tradeable.get(row["date"], set())))
                & (industry >= 0) & np.isfinite(style_z[:, t, :]).all(axis=0))
        block = np.stack([values[position] for values in factor_files])[:, None, :]
        exposure, base, coverage = model._factor_exposure(
            block, len(factors), style_z[:, t:t + 1], dummy, base, 0)
        valid = exposure is not None
        if exposure is None:
            exposure = np.zeros((len(stocks), len(factors)))
        state.write_npz(relative, exposure=exposure, base=base, coverage=coverage,
                        styles=style_z[:, t, :].T, exposure_valid=np.array(valid))
        diagnostic_rows.append({"date": row["date"], "sample_stocks": int(base.sum()),
                                "exposure_valid": int(valid)})
        if (position + 1) % 25 == 0 or position + 1 == len(records):
            print(f"第一步截面 {position + 1}/{len(records)}", flush=True)
    state.write_csv("diagnostics.csv", diagnostic_rows, list(diagnostic_rows[0]))
    state.mark_complete({"factor_names": factors, "factor_count": len(factors),
                         "raw_cache_fingerprint": cache.metadata["fingerprint"],
                         "holding_days": model.HOLDING_DAYS, "styles": list(model.STYLE_NAMES),
                         "dates": len(records), "targets": len(targets), "source_files": source_files})
    return state.root


def _records(state, relative="dates.csv"):
    return pd.read_csv(state.path_for(relative), keep_default_na=False).to_dict("records")


def step2_factor_returns(exposures_dir, output_dir, *, resume=False):
    source = open_stage(exposures_dir, "exposures")
    context = source.read_npz("context.npz")
    if source.manifest["extra"]["source_files"] != _input_files():
        raise ValueError("当前报价/股票轴/flags/行业数据已变，不能与第一步混用")
    identity = {"method": "ols", "holding_days": source.manifest["extra"]["holding_days"],
                "environment": _environment(),
                "label_code": sha256_file(Path(inspect.getfile(build_forward_returns))),
                "code": _code(step2_factor_returns, model.fit_factor_return_details, model._design)}
    state = begin_stage(output_dir, "factor_returns", identity, resume=resume,
                        upstream={"exposures": source.manifest["fingerprint"]})
    if state.complete:
        print(f"复用第二步：{state.root}", flush=True)
        return state.root
    with np.load(Path(model.DATA_PROCESSED) / "panel.npz") as archive:
        panel = {key: archive[key] for key in ("quote_open", "quote_close", "quote_valid",
                                              "ipo_eligible", "panel_schema_version")}
    h = source.manifest["extra"]["holding_days"]
    forward = build_forward_returns(panel, h, dates=context["dates"])
    factors = source.manifest["extra"]["factor_names"]
    controls_count = 1 + context["dummy"].shape[1] + len(source.manifest["extra"]["styles"])
    factor_rows, control_rows, diagnostics = [], [], []
    records = _records(source)
    for position, row in enumerate(records):
        relative = f"regressions/{row['date']}.npz"
        if relative in state.manifest["files"]:
            packed = state.read_npz(relative)
        else:
            sample = source.read_npz(f"exposures/{row['date']}.npz")
            fit = model.fit_factor_return_details(
                sample["exposure"], sample["base"], forward[int(row["index"]):int(row["index"]) + 1], 0,
                sample["styles"].T[:, None, :], context["dummy"])
            if not bool(sample["exposure_valid"]):
                fit.update(factor_returns=None, control_returns=None, status="invalid_exposure")
            packed = {"factor_returns": np.full(len(factors), np.nan) if fit["factor_returns"] is None else fit["factor_returns"],
                      "control_returns": np.full(controls_count, np.nan) if fit["control_returns"] is None else fit["control_returns"],
                      "valid_count": np.array(fit["valid_count"]),
                      "rank": np.array(-1 if fit["rank"] is None else fit["rank"]),
                      "condition_number": np.array(np.nan if fit["condition_number"] is None else fit["condition_number"]),
                      "max_abs_coefficient": np.array(np.nan if fit["max_abs_coefficient"] is None else fit["max_abs_coefficient"]),
                      "status": np.array(fit["status"])}
            state.write_npz(relative, **packed)
        factor_rows.append(packed["factor_returns"])
        control_rows.append(packed["control_returns"])
        diagnostics.append({"date": row["date"], "label_end_date": row["label_end_date"],
                            "status": str(packed["status"].item()), "valid_count": int(packed["valid_count"]),
                            "rank": int(packed["rank"]) if int(packed["rank"]) >= 0 else None,
                            "condition_number": float(packed["condition_number"]),
                            "max_abs_coefficient": float(packed["max_abs_coefficient"])})
        if (position + 1) % 25 == 0 or position + 1 == len(records):
            print(f"第二步回归 {position + 1}/{len(records)}", flush=True)
    state.write_npy("factor_returns.npy", np.asarray(factor_rows))
    state.write_npy("control_returns.npy", np.asarray(control_rows))
    state.write_csv("factor_return_dates.csv", records, list(records[0]))
    state.write_csv("regression_diagnostics.csv", diagnostics, list(diagnostics[0]))
    state.mark_complete({"factor_names": factors, "method": "ols", "holding_days": h,
                         "control_order": ["intercept"] + [f"industry_{i + 1}" for i in range(context["dummy"].shape[1])]
                                          + source.manifest["extra"]["styles"],
                         "raw_cache_fingerprint": source.manifest["extra"]["raw_cache_fingerprint"]})
    return state.root


def step3_predict_alpha(exposures_dir, returns_dir, output_dir, *, window=250, resume=False):
    if window < 1:
        raise ValueError("window必须为正整数观测数")
    exposures = open_stage(exposures_dir, "exposures")
    returns = open_stage(returns_dir, "factor_returns")
    if returns.manifest["upstream"].get("exposures") != exposures.manifest["fingerprint"]:
        raise ValueError("第二步与第一步不是同一批暴露，禁止混用")
    factors = exposures.manifest["extra"]["factor_names"]
    if returns.manifest["extra"]["factor_names"] != factors:
        raise ValueError("因子顺序不一致")
    identity = {"window_observations": window, "environment": _environment(), "code": _code(step3_predict_alpha)}
    state = begin_stage(output_dir, "alpha", identity, resume=resume,
                        upstream={"exposures": exposures.manifest["fingerprint"],
                                  "factor_returns": returns.manifest["fingerprint"]})
    if state.complete:
        print(f"复用第三步：{state.root}", flush=True)
        return state.root
    context = exposures.read_npz("context.npz")
    records, return_records = _records(exposures), _records(returns, "factor_return_dates.csv")
    values = returns.read_npy("factor_returns.npy")
    if ([r["date"] for r in records] != [r["date"] for r in return_records]
            or values.shape != (len(records), len(factors))):
        raise ValueError("因子收益日期/列与暴露不一致")
    rows, coefficient_rows = [], []
    for row in records:
        if not int(row["is_target"]):
            continue
        # Keep zero/NaN rows in the 250-observation window, as in the old model.
        prior = [i for i, past in enumerate(return_records)
                 if int(past["index"]) < int(row["index"]) and past["label_end_date"] <= row["date"]][-window:]
        history = values[prior]
        if not len(prior) or not np.isfinite(history).any():
            raise ValueError(f"{row['date']} 没有已实现的历史因子收益")
        relative = f"alpha/{row['date']}.npz"
        if relative in state.manifest["files"]:
            mean = state.read_npz(relative)["mean_factor"]
        else:
            with np.errstate(invalid="ignore"):
                mean = np.nanmean(history, axis=0)
            mean = np.where(np.isfinite(mean), mean, 0.0)
            sample = exposures.read_npz(f"exposures/{row['date']}.npz")
            alpha = np.full(len(context["stocks"]), np.nan)
            if bool(sample["exposure_valid"]):
                alpha[sample["base"]] = sample["exposure"][sample["base"]] @ mean
            state.write_npz(relative, alpha=alpha, mean_factor=mean)
        rows.append(dict(row, history_count=len(prior),
                         last_history_date=return_records[prior[-1]]["date"],
                         last_label_end_date=return_records[prior[-1]]["label_end_date"]))
        coefficient_rows.append(mean)
    state.write_csv("predictions.csv", rows, list(rows[0]))
    state.write_npy("mean_factor_returns.npy", np.asarray(coefficient_rows))
    state.mark_complete({"factor_names": factors, "window_observations": window,
                         "holding_days": exposures.manifest["extra"]["holding_days"],
                         "raw_cache_fingerprint": exposures.manifest["extra"]["raw_cache_fingerprint"]})
    return state.root


def _write_bundle_flags(state, weight_rows, schedules, flags):
    flag_columns = ["date", "symbol", "is_suspended", "is_st", "limit_status",
                    "is_open_limit", "listed_trading_days"]
    entry = pd.DataFrame([{"date": row["entry_date"], "symbol": row["symbol"],
                           "local_symbol": row["local_symbol"]} for row in weight_rows])
    symbol_map = {row["local_symbol"]: row["symbol"] for row in weight_rows}
    exit_keys = pd.DataFrame([{"date": day, "symbol": symbol_map[name], "local_symbol": name}
                             for day in sorted({row["exit_order_date"] for row in schedules})
                             for name in sorted(symbol_map)])
    counts = {}
    for phase, keys in (("entry", entry), ("exit", exit_keys)):
        merged = keys.merge(flags, left_on=["date", "local_symbol"],
                            right_on=["trade_date", "ts_code"], how="left", validate="many_to_one")
        for name, default in (("is_suspended", 1), ("is_st", 1), ("is_open_limit", 1),
                              ("limit_status", 9), ("listed_trading_days", -1)):
            merged[name] = merged[name].fillna(default).astype(int)
        state.write_csv(f"{phase}_flags.csv", merged[flag_columns].to_dict("records"), flag_columns)
        counts[phase] = len(merged)
    return counts


def step4_weights(exposures_dir, alpha_dir, output_dir, *, max_weight=0.0025, resume=False):
    if not 0 < max_weight <= 1:
        raise ValueError("max_weight必须在(0,1]内")
    exposures = open_stage(exposures_dir, "exposures")
    prediction = open_stage(alpha_dir, "alpha")
    if prediction.manifest["upstream"].get("exposures") != exposures.manifest["fingerprint"]:
        raise ValueError("Alpha与暴露不是同一批数据")
    index_file = Path(model.DATA_RAW) / "index_weight_000905.parquet"
    if not index_file.is_file():
        raise FileNotFoundError("请先准备本地index_weight_000905.parquet；分步研究入口不自动查询数据库")
    identity = {"max_weight": max_weight, "transaction_cost": model.TRANSACTION_COST,
                "environment": _environment(),
                "industry_tolerance": model.INDUSTRY_TOLERANCE, "style_tolerance": model.STYLE_TOLERANCE,
                "index_weights": sha256_file(index_file),
                "code": _code(step4_weights, _write_bundle_flags, model._optimize_weights,
                              model._benchmark_weights, model._load_index_weights, model._gm_symbol)}
    state = begin_stage(output_dir, "weights", identity, resume=resume,
                        upstream={"exposures": exposures.manifest["fingerprint"],
                                  "alpha": prediction.manifest["fingerprint"]})
    if state.complete:
        print(f"复用第四步：{state.root}", flush=True)
        return state.root
    context = exposures.read_npz("context.npz")
    index_weights = model._load_index_weights()
    stocks, dummy = context["stocks"], context["dummy"]
    previous = np.zeros(len(stocks))
    weight_rows, schedules, diagnostic_rows = [], [], []
    for row in _records(prediction, "predictions.csv"):
        sample = exposures.read_npz(f"exposures/{row['date']}.npz")
        alpha = prediction.read_npz(f"alpha/{row['date']}.npz")["alpha"]
        style = sample["styles"]
        indices = np.flatnonzero(sample["base"] & np.isfinite(alpha) & np.isfinite(style).all(axis=1))
        status, solved_n = "too few stocks", 0
        weights = None
        relative = f"solutions/{row['date']}.npz"
        if relative in state.manifest["files"]:
            packed = state.read_npz(relative)
            if not np.array_equal(packed["indices"], indices):
                raise ValueError("缓存优化样本不一致")
            status, solved_n = str(packed["status"].item()), int(packed["universe"])
            weights = packed["weights"] if bool(packed["success"]) else None
        else:
            if len(indices) >= 100:
                benchmark = model._benchmark_weights(index_weights, row["date"], stocks)
                weights, status, solved_n = model._optimize_weights(
                    alpha[indices], style[indices], dummy[indices], benchmark[indices],
                    previous[indices], row["date"], max_weight)
            state.write_npz(relative, indices=indices, weights=np.empty(0) if weights is None else weights,
                            success=np.array(weights is not None), status=np.array(status), universe=np.array(solved_n))
        diagnostic_rows.append({"date": row["date"], "status": status, "universe": solved_n})
        if weights is None:
            continue
        period = len(schedules) + 1
        previous = np.zeros(len(stocks))
        previous[indices] = weights
        count = 0
        for index, weight in zip(indices, weights):
            if weight > 1e-8:
                count += 1
                weight_rows.append({"period_id": period, "date": row["date"],
                                    "entry_date": row["entry_date"], "exit_order_date": row["exit_order_date"],
                                    "exit_date": row["exit_date"], "local_symbol": stocks[index],
                                    "symbol": model._gm_symbol(stocks[index]), "weight": float(weight),
                                    "alpha": float(alpha[index]), "coverage": float(sample["coverage"][index])})
        schedules.append({"period_id": period, "signal_date": row["date"], "entry_date": row["entry_date"],
                          "exit_order_date": row["exit_order_date"], "exit_date": row["exit_date"],
                          "target_count": count, "factor": "style_neutral_multifactor"})
    if not schedules:
        raise ValueError("没有可解的组合；见输入样本和优化参数")
    state.write_csv("weights.csv", weight_rows, list(weight_rows[0]))
    state.write_csv("schedules.csv", schedules, list(schedules[0]))
    axis = context["dates"].tolist()
    targets = context["target_indices"]
    calendar = [{"date": axis[i]} for i in range(int(targets[0]), int(targets[-1]) + model.HOLDING_DAYS + 2)]
    state.write_csv("calendar.csv", calendar, ["date"])
    state.write_csv("optimization_diagnostics.csv", diagnostic_rows, list(diagnostic_rows[0]))
    flags = _flags_frame(exposures.path_for("flags.csv"))
    flag_counts = _write_bundle_flags(state, weight_rows, schedules, flags)
    state.mark_complete({"factor": "style_neutral_multifactor_weights",
                         "factor_names": exposures.manifest["extra"]["factor_names"],
                         "holding_days": model.HOLDING_DAYS, "flags": flag_counts,
                         "raw_cache_fingerprint": exposures.manifest["extra"]["raw_cache_fingerprint"],
                         "weight_rows": len(weight_rows), "period_count": len(schedules)})
    print(f"第四步权重已保存：{state.root}", flush=True)
    return state.root


def cli(stage, argv=None):
    parser = argparse.ArgumentParser(description=f"Style-neutral research: {stage}")
    root = Path(model.OUTPUT) / "style_neutral_multifactor" / "research" / "baseline_v1"
    parser.add_argument("--run-dir", type=Path, default=root)
    parser.add_argument("--resume", action="store_true")
    if stage in ("exposures", "all"):
        parser.add_argument("--work-dir", type=Path, default=Path(os.environ.get(
            "GTJA_WORK_DIR", str(Path(tempfile.gettempdir()) / "gtja191_work"))) / "four_step")
        parser.add_argument("--history-start", default="2015-01-01")
        parser.add_argument("--start", default="2021-01-04")
        parser.add_argument("--end", default="2026-08-31")
        parser.add_argument("--max-periods", type=int, default=None)
    parser.add_argument("--exposures-dir", type=Path, default=None)
    if stage in ("alpha", "all"):
        parser.add_argument("--returns-dir", type=Path, default=None)
        parser.add_argument("--window", type=int, default=model.FACTOR_RETURN_WINDOW,
                            help="历史因子收益观测数，不是交易日数")
    if stage in ("weights", "all"):
        parser.add_argument("--alpha-dir", type=Path, default=None)
        parser.add_argument("--max-weight", type=float, default=0.0025)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    paths = {"exposures": args.exposures_dir or args.run_dir / "01_exposures",
             "factor_returns": getattr(args, "returns_dir", None) or args.run_dir / "02_factor_returns_ols",
             "alpha": getattr(args, "alpha_dir", None) or args.run_dir / "03_alpha_ols",
             "weights": args.run_dir / "04_weights_ols"}
    stages = ("exposures", "factor_returns", "alpha", "weights") if stage == "all" else (stage,)
    if args.output_dir is not None:
        if stage == "all":
            parser.error("完整流程请使用--run-dir；--output-dir只供单步使用")
        paths[stage] = args.output_dir
    for name in stages:
        if name == "exposures":
            step1_exposures(paths[name], args.work_dir, history_start=args.history_start,
                            start=args.start, end=args.end, max_periods=args.max_periods, resume=args.resume)
        elif name == "factor_returns":
            step2_factor_returns(paths["exposures"], paths[name], resume=args.resume)
        elif name == "alpha":
            step3_predict_alpha(paths["exposures"], paths["factor_returns"], paths[name],
                                window=args.window, resume=args.resume)
        elif name == "weights":
            step4_weights(paths["exposures"], paths["alpha"], paths[name],
                          max_weight=args.max_weight, resume=args.resume)
