# coding=utf-8
"""Shared numerical helpers for the legacy style-neutral four-step model.

This module is a structural extraction of the original step6 script.  It keeps
its numerical conventions unchanged: factorwise median fill before OLS
residualization, K-1 industry dummies, unconstrained least squares (including
rank-deficient fits), and the original local-universe turnover formulation.
These are legacy research conventions, not corrections to the model.

Importing the module does not run a pipeline, read data, or create outputs.
DATA_RAW, DATA_PROCESSED and OUTPUT remain module globals for callers that
need to redirect inputs; patch those globals here when using these helpers.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import linprog

from config.settings import DATA_RAW, DATA_PROCESSED, OUTPUT
from src.data.raw_cache import RawFactorCache

PROJECT_ROOT = Path(__file__).resolve().parents[2]

HOLDING_DAYS = 5
FACTOR_RETURN_WINDOW = 250
MIN_COVERAGE = 0.5
TRANSACTION_COST = 0.003
INDUSTRY_TOLERANCE = 0.05
STYLE_TOLERANCE = 0.1
EXCLUDED_FACTORS = {"alpha30", "alpha138"}
STYLE_NAMES = ("size", "momentum_20", "volatility_20")


def _load_raw_cache():
    root = Path(DATA_PROCESSED) / "factor_raw"
    pointer = json.loads((root / "latest.json").read_text(encoding="utf-8"))
    fingerprint = pointer.get("fingerprint")
    manifest = json.loads((root / fingerprint / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("complete") is not True:
        raise ValueError("原始因子缓存未完成")
    return RawFactorCache(
        DATA_PROCESSED, manifest["metadata"], manifest["shape"],
        manifest["horizons"], _readonly=True,
    )


def _industry_mapping(stocks):
    path = Path(DATA_RAW) / "申万一级行业分类_最新版.csv"
    frame = pd.read_csv(path, encoding="utf-8")
    code_col, name_col = frame.columns[0], frame.columns[2]
    frame = frame[[code_col, name_col]].copy()
    frame.columns = ["ts_code", "industry"]
    frame = frame.drop_duplicates("ts_code")
    codes = pd.Categorical(frame["industry"]).codes
    mapping = dict(zip(frame["ts_code"], codes))
    industry = np.full(len(stocks), -1, dtype=np.int32)
    for i, symbol in enumerate(stocks):
        if symbol in mapping:
            industry[i] = int(mapping[symbol])
    return industry, int(max(codes.max() + 1, 1))


def _dummy_matrix(industry, count):
    result = np.zeros((len(industry), max(count - 1, 0)), dtype=np.float64)
    for index in range(1, count):
        result[:, index - 1] = (industry == index).astype(np.float64)
    return result


def _gm_symbol(local_symbol):
    if local_symbol.endswith(".SH"):
        return "SHSE." + local_symbol[:-3]
    if local_symbol.endswith(".SZ"):
        return "SZSE." + local_symbol[:-3]
    if local_symbol.endswith(".BJ"):
        return "BJSE." + local_symbol[:-3]
    raise ValueError(f"无法映射股票代码: {local_symbol}")


def _zscore_rows(values, eligible):
    result = np.full(values.shape, np.nan, dtype=np.float64)
    for t in range(values.shape[0]):
        mask = eligible[t] & np.isfinite(values[t])
        if mask.sum() < 2:
            continue
        x = values[t, mask]
        mean = float(np.mean(x))
        std = float(np.std(x))
        if np.isfinite(std) and std > 0:
            result[t, mask] = (x - mean) / std
    return result


def _style_panel(panel, eligible):
    close = np.asarray(panel["quote_close"], dtype=np.float64)
    circ_mv = np.asarray(panel["circ_mv"], dtype=np.float64)
    size = np.where(circ_mv > 0, np.log(circ_mv), np.nan)
    momentum = np.full(close.shape, np.nan, dtype=np.float64)
    momentum[20:] = close[20:] / close[:-20] - 1.0
    ret = np.full(close.shape, np.nan, dtype=np.float64)
    ret[1:] = close[1:] / close[:-1] - 1.0
    volatility = pd.DataFrame(ret).rolling(20, min_periods=20).std().to_numpy()
    valid = eligible & np.isfinite(size)
    size_z = _zscore_rows(size, valid)
    valid = eligible & np.isfinite(momentum)
    momentum_z = _zscore_rows(momentum, valid)
    valid = eligible & np.isfinite(volatility)
    volatility_z = _zscore_rows(volatility, valid)
    styles = np.stack([size_z, momentum_z, volatility_z], axis=0)
    return styles


def _load_flags(dates):
    path = Path(DATA_RAW) / "stock_flags.parquet"
    frame = pd.read_parquet(path)
    frame["trade_date"] = pd.to_datetime(frame["trade_date"]).dt.strftime("%Y-%m-%d")
    frame = frame[frame["trade_date"].isin(dates)].copy()
    frame = frame.drop_duplicates(["trade_date", "ts_code"], keep="last")
    result = {}
    for day, group in frame.groupby("trade_date"):
        suspended = group["is_suspended"].fillna(1).astype(int) != 0
        is_st = group["is_st"].fillna(1).astype(int) != 0
        limit = pd.to_numeric(group["limit_status"], errors="coerce")
        hit = limit.isna() | limit.isin([2, 3, 5, 6])
        result[day] = set(group.loc[~(suspended | is_st | hit), "ts_code"])
    return result


def _flag_source(dates):
    path = Path(DATA_RAW) / "stock_flags.parquet"
    frame = pd.read_parquet(path)
    frame["trade_date"] = pd.to_datetime(frame["trade_date"]).dt.strftime("%Y-%m-%d")
    frame = frame[frame["trade_date"].isin(dates)].copy()
    frame = frame.drop_duplicates(["trade_date", "ts_code"], keep="last")
    return frame[["trade_date", "ts_code", "is_suspended", "is_st",
                  "limit_status", "is_open_limit", "listed_trading_days"]]


def _load_index_weights():
    path = Path(DATA_RAW) / "index_weight_000905.parquet"
    if path.is_file():
        frame = pd.read_parquet(path)
    else:
        from src.data.ddb_client import DDBClient
        with DDBClient() as client:
            frame = client.session.run('''
                select index_code, con_code, trade_date, weight
                from loadTable("dfs://d1_day","index_weight")
                where index_code = "000905.SH"
                  and trade_date >= 2015.01.01
                  and trade_date <= 2026.08.31
                order by trade_date, con_code
            ''')
        frame["trade_date"] = pd.to_datetime(frame["trade_date"])
        frame.to_parquet(path, index=False)
    frame["trade_date"] = pd.to_datetime(frame["trade_date"])
    frame["con_code"] = frame["con_code"].astype(str)
    frame["weight"] = frame["weight"].astype(float) / 100.0
    return frame


def _benchmark_weights(index_weights, day, stocks):
    prior = index_weights[index_weights["trade_date"] <= pd.Timestamp(day)]
    if prior.empty:
        raise ValueError(f"没有 {day} 之前的中证500权重")
    last_day = prior["trade_date"].max()
    rows = prior[prior["trade_date"] == last_day]
    mapping = dict(zip(rows["con_code"], rows["weight"]))
    values = np.array([mapping.get(symbol, 0.0) for symbol in stocks], dtype=np.float64)
    total = float(values.sum())
    if not np.isfinite(total) or total <= 0:
        raise ValueError(f"{day} 中证500权重为空")
    return values / total


def _design(style_z, dummy, base, t):
    columns = [np.ones(int(base.sum()), dtype=np.float64)]
    if dummy.shape[1]:
        columns.append(dummy[base])
    columns.append(style_z[:, t, base].T)
    return np.column_stack(columns)


def _factor_exposure(raw_mem, factor_count, style_z, dummy, base, t):
    factors = np.asarray(raw_mem[:, t, :].T, dtype=np.float64)
    finite = np.isfinite(factors)
    coverage = finite.sum(axis=1) / float(factor_count)
    base = base & (coverage >= MIN_COVERAGE)
    if base.sum() < 50:
        return None, base, coverage
    design = _design(style_z, dummy, base, t)
    block = factors[base]
    finite_block = finite[base]
    median = np.nanmedian(np.where(finite_block, block, np.nan), axis=0)
    median = np.where(np.isfinite(median), median, 0.0)
    filled = np.where(finite_block, block, median[None, :])
    try:
        beta = np.linalg.lstsq(design, filled, rcond=None)[0]
    except np.linalg.LinAlgError as exc:
        raise RuntimeError(f"因子正交化失败: {t}") from exc
    residual = filled - design @ beta
    mean = np.nanmean(np.where(finite_block, residual, np.nan), axis=0)
    std = np.nanstd(np.where(finite_block, residual, np.nan), axis=0)
    exposure = np.zeros_like(residual)
    valid = finite_block & np.isfinite(std)[None, :] & (std[None, :] > 0)
    exposure[valid] = (residual[valid] - np.take(mean, np.where(valid)[1])) / np.take(std, np.where(valid)[1])
    full_exposure = np.zeros((factors.shape[0], factor_count), dtype=np.float64)
    full_exposure[base] = exposure
    return full_exposure, base, coverage


def _factor_return(exposure, base, forward, t, style_z, dummy):
    returns = forward[t]
    valid = base & np.isfinite(returns)
    if valid.sum() < 50:
        return None
    design = _design(style_z, dummy, valid, t)
    z = np.column_stack([design, exposure[valid]])
    try:
        beta = np.linalg.lstsq(z, returns[valid], rcond=None)[0]
    except np.linalg.LinAlgError:
        return None
    return beta[design.shape[1]:]


def _optimize_weights(alpha, style, industry, benchmark, previous, day, max_weight):
    universe = np.isfinite(alpha) & np.isfinite(style).all(axis=1) & np.isfinite(industry).all(axis=1)
    if universe.sum() < 100 or max_weight * universe.sum() < 1.0:
        return None, "too few stocks or max-weight infeasible", 0
    alpha = alpha[universe]
    style = style[universe]
    industry = industry[universe]
    benchmark = benchmark[universe]
    previous = previous[universe]
    benchmark = benchmark / benchmark.sum()
    benchmark_style = benchmark @ style
    benchmark_industry = benchmark @ industry
    industry_tolerance = INDUSTRY_TOLERANCE * np.maximum(np.abs(benchmark_industry), 0.01)
    n = len(alpha)
    c = np.concatenate([-alpha, np.full(2 * n, TRANSACTION_COST / 2.0)])
    a_eq_sum = sparse.csr_matrix(np.concatenate([np.ones((1, n)), np.zeros((1, 2 * n))], axis=1))
    turnover_rows = sparse.hstack([
        sparse.eye(n, format="csr"),
        -sparse.eye(n, format="csr"),
        sparse.eye(n, format="csr"),
    ], format="csr")
    a_eq = sparse.vstack([a_eq_sum, turnover_rows], format="csr")
    b_eq = np.concatenate([[1.0], previous])
    industry_part = np.hstack([industry.T, np.zeros((industry.shape[1], 2 * n))])
    style_part = np.hstack([style.T, np.zeros((style.shape[1], 2 * n))])
    a_ub = np.vstack([
        industry_part,
        -industry_part,
        style_part,
        -style_part,
    ])
    b_ub = np.concatenate([
        benchmark_industry + industry_tolerance,
        -benchmark_industry + industry_tolerance,
        benchmark_style + STYLE_TOLERANCE,
        -benchmark_style + STYLE_TOLERANCE,
    ])
    bounds = [(0.0, max_weight)] * n + [(0.0, None)] * (2 * n)
    result = linprog(c, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=b_eq,
                     bounds=bounds, method="highs")
    if not result.success:
        return None, result.message, n
    weights = result.x[:n]
    if not np.isfinite(weights).all() or weights.sum() <= 0:
        return None, "invalid solution", n
    return weights, "ok", n


def fit_factor_return_details(exposure, base, forward, t, style_z, dummy):
    """Fit the legacy factor-return regression and retain its diagnostics.

    The design is identical to :func:`_factor_return`: intercept, K-1 industry
    dummies, the style columns, then factor exposures.  Exactly one call to
    ``np.linalg.lstsq(z, returns[valid], rcond=None)`` supplies the coefficients,
    rank and singular values.  Rank deficiency is reported, not rejected, so
    successful fits retain the legacy minimum-norm OLS coefficients.

    ``control_returns`` follows the design order above.  ``condition_number``
    is the ratio of the largest to smallest returned singular value (infinite
    for an empty or zero minimum singular value); ``max_abs_coefficient``
    covers both controls and factors.  Failed fits return ``None`` for the
    coefficient arrays and unavailable diagnostics, with an explicit status.
    """
    returns = forward[t]
    valid = base & np.isfinite(returns)
    valid_count = int(valid.sum())
    details = {
        "factor_returns": None,
        "control_returns": None,
        "valid_count": valid_count,
        "rank": None,
        "singular_values": None,
        "condition_number": None,
        "max_abs_coefficient": None,
        "status": "too_few_observations",
    }
    if valid_count < 50:
        return details
    design = _design(style_z, dummy, valid, t)
    z = np.column_stack([design, exposure[valid]])
    try:
        beta, _, rank, singular_values = np.linalg.lstsq(
            z, returns[valid], rcond=None
        )
    except np.linalg.LinAlgError:
        details["status"] = "lstsq_failed"
        return details
    condition_number = (
        float(singular_values[0] / singular_values[-1])
        if len(singular_values) and singular_values[-1] > 0
        else float("inf")
    )
    details.update({
        "factor_returns": beta[design.shape[1]:],
        "control_returns": beta[:design.shape[1]],
        "rank": int(rank),
        "singular_values": singular_values,
        "condition_number": condition_number,
        "max_abs_coefficient": float(np.max(np.abs(beta))),
        "status": "ok",
    })
    return details
