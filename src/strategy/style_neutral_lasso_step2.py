"""Independent Lasso variant of stage 2; the OLS stages are unchanged."""
from __future__ import annotations

import argparse
import importlib.metadata
import inspect
from pathlib import Path

import numpy as np

from . import style_neutral_model as model
from . import style_neutral_pipeline as pipeline
from . import style_neutral_lasso as lasso
from .style_neutral_store import begin_stage, open_stage, sha256_file
from src.data.panel_utils import build_forward_returns


def _sklearn_version():
    try:
        return importlib.metadata.version("scikit-learn")
    except importlib.metadata.PackageNotFoundError as exc:
        raise RuntimeError("请先在当前环境运行 python -m pip install -c constraints-tslib-py311.txt -r requirements-lasso.txt") from exc


def _validate(penalty, max_iter, tol):
    if isinstance(penalty, bool) or not np.isfinite(penalty) or penalty <= 0:
        raise ValueError("penalty必须为有限正数；OLS请使用原第二步入口")
    if isinstance(max_iter, bool) or not isinstance(max_iter, (int, np.integer)) or max_iter < 1:
        raise ValueError("max_iter必须为正整数")
    if isinstance(tol, bool) or not np.isfinite(tol) or not 0 < tol < 1:
        raise ValueError("tol必须在(0,1)内")


def _number(details, key, default=np.nan):
    value = details.get(key)
    return default if value is None else value


def _failure_record(exc, date):
    details = getattr(exc, "details", {})
    record = {"date": date, "status": "failed", "exception": type(exc).__name__, "message": str(exc)}
    for key in ("status", "n_iter", "nonzero_count", "duality_gap", "sklearn_dual_gap",
                "kkt_violation", "objective", "valid_count"):
        value = details.get(key)
        if isinstance(value, (int, np.integer)):
            record[key] = int(value)
        elif isinstance(value, (float, np.floating)):
            record[key] = float(value) if np.isfinite(value) else None
        elif isinstance(value, str):
            record[key] = value
    return record


def step2_lasso(exposures_dir, output_dir, *, penalty, max_iter=10000, tol=1e-8, resume=False):
    """Fit each saved cross section with factor-only L1 regularization.

    Lambda is fixed explicitly for this experiment, not selected using future
    prediction dates or whole-backtest performance. Zero coefficients remain
    zeros in the full factor axis consumed by the unchanged mean predictor.
    """
    _validate(penalty, max_iter, tol)
    version = _sklearn_version()
    source = open_stage(exposures_dir, "exposures")
    context = source.read_npz("context.npz")
    if source.manifest["extra"]["source_files"] != pipeline._input_files():
        raise ValueError("当前报价/股票轴/flags/行业数据已变，不能与第一步混用")
    h = source.manifest["extra"]["holding_days"]
    factors = source.manifest["extra"]["factor_names"]
    styles = source.manifest["extra"]["styles"]
    controls_count = 1 + context["dummy"].shape[1] + len(styles)
    identity = {"method": "lasso", "penalty": float(penalty), "max_iter": int(max_iter),
                "tol": float(tol), "holding_days": h, "environment": pipeline._environment(),
                "scikit_learn": version, "factor_penalty_only": True,
                "residualization": "same-valid-sample FWL of both X and y; no second scaling",
                "label_code": sha256_file(Path(inspect.getfile(build_forward_returns))),
                "solver_code": sha256_file(Path(inspect.getfile(lasso))),
                "adapter_code": sha256_file(Path(__file__)),
                "shared_code": pipeline._code(pipeline._input_files, pipeline._records, model._design)}
    state = begin_stage(output_dir, "factor_returns", identity, resume=resume,
                        upstream={"exposures": source.manifest["fingerprint"]})
    if state.complete:
        print(f"复用Lasso第二步：{state.root}", flush=True)
        return state.root
    with np.load(Path(model.DATA_PROCESSED) / "panel.npz") as archive:
        panel = {key: archive[key] for key in ("quote_open", "quote_close", "quote_valid",
                                              "ipo_eligible", "panel_schema_version")}
    forward = build_forward_returns(panel, h, dates=context["dates"])
    records = pipeline._records(source)
    factor_rows, control_rows, diagnostics = [], [], []
    valid_dates, zero_dates = 0, 0
    for position, row in enumerate(records):
        relative = f"regressions/{row['date']}.npz"
        if relative in state.manifest["files"]:
            packed = state.read_npz(relative)
        else:
            sample = source.read_npz(f"exposures/{row['date']}.npz")
            if not bool(sample["exposure_valid"]):
                fit = {"factor_returns": None, "control_returns": None,
                       "valid_count": int((sample["base"] & np.isfinite(forward[int(row["index"])] )).sum()),
                       "status": "invalid_exposure"}
            else:
                try:
                    fit = lasso.fit_lasso_factor_return_details(
                        sample["exposure"], sample["base"],
                        forward[int(row["index"]):int(row["index"]) + 1], 0,
                        sample["styles"].T[:, None, :], context["dummy"],
                        penalty=penalty, max_iter=max_iter, tol=tol)
                except Exception as exc:
                    state.write_json(f"failures/{row['date']}.json", _failure_record(exc, row["date"]))
                    raise RuntimeError(f"{row['date']} Lasso回归失败；已完成日期已保存。详情：{exc}") from exc
            packed = {
                "factor_returns": np.full(len(factors), np.nan) if fit["factor_returns"] is None else fit["factor_returns"],
                "control_returns": np.full(controls_count, np.nan) if fit["control_returns"] is None else fit["control_returns"],
                "valid_count": np.array(fit["valid_count"]),
                "rank": np.array(_number(fit, "rank", -1)),
                "condition_number": np.array(_number(fit, "condition_number")),
                "max_abs_coefficient": np.array(_number(fit, "max_abs_coefficient")),
                "status": np.array(fit["status"]),
                "n_iter": np.array(_number(fit, "n_iter", 0)),
                "nonzero_count": np.array(_number(fit, "nonzero_count", 0)),
                "duality_gap": np.array(_number(fit, "duality_gap")),
                "sklearn_dual_gap": np.array(_number(fit, "sklearn_dual_gap")),
                "kkt_violation": np.array(_number(fit, "kkt_violation")),
                "objective": np.array(_number(fit, "objective")),
                "control_rank": np.array(_number(fit, "control_rank", -1)),
                "effective_factor_count": np.array(_number(fit, "effective_factor_count", 0)),
            }
            state.write_npz(relative, **packed)
        factor_rows.append(packed["factor_returns"])
        control_rows.append(packed["control_returns"])
        status = str(packed["status"].item())
        if status == "ok":
            valid_dates += 1
            zero_dates += int(int(packed["nonzero_count"]) == 0)
        diagnostics.append({"date": row["date"], "label_end_date": row["label_end_date"],
                            "status": status, "penalty": float(penalty),
                            **{key: packed[key].item() for key in (
                                "valid_count", "rank", "condition_number", "max_abs_coefficient",
                                "n_iter", "nonzero_count", "duality_gap", "sklearn_dual_gap",
                                "kkt_violation", "objective", "control_rank", "effective_factor_count")}})
        if (position + 1) % 25 == 0 or position + 1 == len(records):
            print(f"Lasso第二步 {position + 1}/{len(records)}；λ={penalty:g}；当前非零因子{int(packed['nonzero_count'])}", flush=True)
    if not valid_dates:
        raise ValueError("没有任何有效Lasso回归截面，阶段未发布为完成")
    coefficients = np.asarray(factor_rows)
    state.write_npy("factor_returns.npy", coefficients)
    state.write_npy("control_returns.npy", np.asarray(control_rows))
    state.write_csv("factor_return_dates.csv", records, list(records[0]))
    state.write_csv("regression_diagnostics.csv", diagnostics, list(diagnostics[0]))
    finite = np.isfinite(coefficients)
    frequency = [{"factor": name, "valid_dates": int(finite[:, j].sum()),
                  "nonzero_dates": int((finite[:, j] & (coefficients[:, j] != 0)).sum()),
                  "selection_frequency": float((finite[:, j] & (coefficients[:, j] != 0)).sum() / valid_dates)}
                 for j, name in enumerate(factors)]
    state.write_csv("factor_selection.csv", frequency, list(frequency[0]))
    state.mark_complete({"factor_names": factors, "method": "lasso", "penalty": float(penalty),
                         "max_iter": int(max_iter), "tol": float(tol), "holding_days": h,
                         "control_order": ["intercept"] + [f"industry_{i + 1}" for i in range(context["dummy"].shape[1])] + styles,
                         "raw_cache_fingerprint": source.manifest["extra"]["raw_cache_fingerprint"],
                         "valid_dates": valid_dates, "all_zero_factor_dates": zero_dates})
    print(f"Lasso因子收益已保存：{state.root}；有效{valid_dates}期，其中全零{zero_dates}期", flush=True)
    return state.root


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path,
                        default=Path(model.OUTPUT) / "style_neutral_multifactor" / "research" / "baseline_v1")
    parser.add_argument("--exposures-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--penalty", "--lambda", dest="penalty", type=float, required=True,
                        help="显式指定λ，目标为RSS/(2N)+λ*sum(abs(因子系数))；不自动调参")
    parser.add_argument("--max-iter", type=int, default=10000)
    parser.add_argument("--tol", type=float, default=1e-8)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    try:
        _validate(args.penalty, args.max_iter, args.tol)
    except ValueError as exc:
        parser.error(str(exc))
    exposures = args.exposures_dir or args.run_dir / "01_exposures"
    if not (exposures / "manifest.json").is_file():
        parser.error(f"缺少第一步缓存：{exposures}；请先运行 scripts/style_neutral/step1_exposures.py")
    output = args.output_dir or args.run_dir / "02_factor_returns_lasso"
    step2_lasso(exposures, output, penalty=args.penalty,
                max_iter=args.max_iter, tol=args.tol, resume=args.resume)


if __name__ == "__main__":
    main()
