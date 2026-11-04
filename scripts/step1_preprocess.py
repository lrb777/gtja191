# coding=utf-8
"""Build factor inputs and separate, unfilled genuine quote endpoints.

Keep all configured history for indicator warmup. Quote/IPO masks describe
sample eligibility independently of price history and optional factor filling.
"""
import sys
from pathlib import Path
import warnings

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from config.settings import DATA_RAW, DATA_PROCESSED, DATA_START, DATA_END, STOP_FILL_DAYS


def _dates(values, source):
    dates = pd.to_datetime(values, errors="raise")
    if dates.isna().any():
        raise ValueError(f"{source}: trade_date contains missing dates")
    return dates.dt.normalize()


def _unique(frame, keys, source):
    duplicate = frame.duplicated(keys, keep=False)
    if duplicate.any():
        sample = frame.loc[duplicate, keys].head(3).to_dict("records")
        raise ValueError(f"{source}: duplicate {keys} keys: {sample}")


def _float(frame, column):
    # Match pandas Decimal -> float exactly at limit tolerance boundaries.
    return frame[column].astype(float).to_numpy(copy=True)


def _calendar(raw_dates, start, end):
    path = DATA_RAW / "trade_dates.csv"
    if not path.exists():
        raise FileNotFoundError(f"Trading calendar missing: {path}; run Step0 first")
    calendar = pd.read_csv(path, dtype={"trade_date": str})
    if "trade_date" not in calendar:
        raise ValueError(f"{path}: trade_date column is required")
    calendar["trade_date"] = _dates(calendar["trade_date"], str(path))
    _unique(calendar, ["trade_date"], str(path))
    dates = pd.DatetimeIndex(calendar.loc[
        calendar["trade_date"].between(start, end), "trade_date"
    ].sort_values())
    if not len(dates):
        raise ValueError("Configured DATA_START..DATA_END contains no calendar dates")
    missing = pd.DatetimeIndex(raw_dates.unique()).difference(dates)
    if len(missing):
        raise ValueError(f"Trading calendar is missing raw quote dates: {list(missing[:5])}")
    return dates


def _attach_circ_mv(frame, start, end):
    # Embedded values are authoritative; avoid _x/_y and multiplying quote rows.
    if "circ_mv" in frame:
        return frame
    path = DATA_RAW / "circ_mv.parquet"
    if not path.exists():
        warnings.warn("circ_mv is unavailable; market-cap neutralization requires real market-cap data", UserWarning)
        frame["circ_mv"] = np.nan
        return frame
    circ = pd.read_parquet(path)
    required = ["ts_code", "trade_date", "circ_mv"]
    if any(column not in circ for column in required):
        raise ValueError(f"{path}: required columns are {required}")
    circ = circ[required].copy()
    if circ["ts_code"].isna().any():
        raise ValueError(f"{path}: ts_code contains missing values")
    circ["ts_code"] = circ["ts_code"].astype(str)
    circ["trade_date"] = _dates(circ["trade_date"], str(path))
    circ = circ[circ["trade_date"].between(start, end)]
    _unique(circ, ["ts_code", "trade_date"], str(path))
    return frame.merge(circ, on=["ts_code", "trade_date"], how="left", validate="many_to_one")


def _fill_prices(array, limit):
    """Fill at most ``limit`` consecutive calendar trading dates, in place."""
    counts = np.zeros(array.shape[1], dtype=np.int32)
    for t in range(1, array.shape[0]):
        missing = np.isnan(array[t])
        counts[missing] += 1
        counts[~missing] = 0
        fill = missing & (counts <= limit)
        array[t, fill] = array[t - 1, fill]


def main():
    start, end = pd.Timestamp(DATA_START), pd.Timestamp(DATA_END)
    if start > end:
        raise ValueError("DATA_START must be on or before DATA_END")
    if int(STOP_FILL_DAYS) != STOP_FILL_DAYS or STOP_FILL_DAYS < 0:
        raise ValueError("STOP_FILL_DAYS must be a nonnegative integer")

    print("Loading raw quote history...")
    frame = pd.read_parquet(DATA_RAW / "stock_daily.parquet")
    required = ["ts_code", "trade_date", "open", "high", "low", "close", "vol", "amount", "adj_factor"]
    if any(column not in frame for column in required):
        raise ValueError(f"stock_daily.parquet: required columns are {required}")
    if frame["ts_code"].isna().any():
        raise ValueError("stock_daily.parquet: ts_code contains missing values")
    frame["ts_code"] = frame["ts_code"].astype(str)
    frame["trade_date"] = _dates(frame["trade_date"], "stock_daily.parquet")
    frame = frame[frame["trade_date"].between(start, end)].copy()
    _unique(frame, ["ts_code", "trade_date"], "stock_daily.parquet")
    if frame.empty:
        raise ValueError("No raw quote records in DATA_START..DATA_END")
    dates = _calendar(frame["trade_date"], start, end)
    frame = _attach_circ_mv(frame, start, end)
    frame = frame.sort_values(["ts_code", "trade_date"]).reset_index(drop=True)
    stocks = pd.Index(sorted(frame["ts_code"].unique()))
    shape = (len(dates), len(stocks))
    row_i = dates.get_indexer(frame["trade_date"])
    col_i = stocks.get_indexer(frame["ts_code"])

    def scatter(values, dtype=np.float64, missing=np.nan):
        array = np.full(shape, missing, dtype=dtype)
        array[row_i, col_i] = values
        return array

    adj = _float(frame, "adj_factor")
    raw_volume = _float(frame, "vol")
    adj_valid = np.isfinite(adj) & (adj > 0)
    adjusted_volume = np.full(len(frame), np.nan)
    volume_valid = adj_valid & np.isfinite(raw_volume) & (raw_volume >= 0)
    with np.errstate(divide="ignore", over="ignore", under="ignore", invalid="ignore"):
        adjusted_volume[volume_valid] = raw_volume[volume_valid] / adj[volume_valid]
    invalid_volume = (~np.isfinite(adjusted_volume) | (adjusted_volume < 0)
                      | ((raw_volume > 0) & (adjusted_volume == 0)))
    adjusted_volume[invalid_volume] = np.nan
    positive_volume = np.isfinite(adjusted_volume) & (adjusted_volume > 0)
    raw_prices = {field: _float(frame, field) for field in ["open", "high", "low", "close"]}
    panel = {}
    for field, raw_price in raw_prices.items():
        good = positive_volume & np.isfinite(raw_price) & (raw_price > 0)
        adjusted = np.full(len(frame), np.nan)
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            adjusted[good] = raw_price[good] * adj[good]
        adjusted[~np.isfinite(adjusted) | (adjusted <= 0)] = np.nan
        panel[field] = scatter(adjusted)

    # These copies are never filled, even if factor prices permit short gaps.
    panel["quote_open"] = panel["open"].copy()
    panel["quote_close"] = panel["close"].copy()
    panel["quote_valid"] = np.isfinite(panel["quote_open"]) & np.isfinite(panel["quote_close"])

    panel["vol"] = scatter(adjusted_volume)
    amount = _float(frame, "amount")
    amount[~np.isfinite(amount) | (amount < 0)] = np.nan
    panel["amount"] = scatter(amount)  # Cash amount has no share adjustment.
    vwap = np.full(len(frame), np.nan)
    good_vwap = positive_volume & np.isfinite(amount) & (amount > 0)
    with np.errstate(divide="ignore", over="ignore", under="ignore", invalid="ignore"):
        vwap[good_vwap] = amount[good_vwap] / adjusted_volume[good_vwap] * 10.0
    vwap[~np.isfinite(vwap) | (vwap <= 0)] = np.nan
    panel["vwap"] = scatter(vwap)

    for field in ["total_mv", "circ_mv"]:
        if field not in frame:
            warnings.warn(f"{field} is unavailable; its panel values will be NaN", UserWarning)
            frame[field] = np.nan
        values = _float(frame, field)
        values[~np.isfinite(values) | (values <= 0)] = np.nan
        panel[field] = scatter(values)

    raw_close = raw_prices["close"]
    for field, source, is_up in [("is_limit_up", "up_limit", True), ("is_limit_down", "down_limit", False)]:
        if source in frame:
            limit = _float(frame, source)
            known = np.isfinite(limit) & (limit > 0) & np.isfinite(raw_close) & (raw_close > 0)
            flag = known & (raw_close >= limit * 0.999) if is_up else known & (raw_close <= limit * 1.001)
        else:
            warnings.warn(f"{source} is unavailable; {field} cannot identify limits", UserWarning)
            flag = np.zeros(len(frame), dtype=bool)
        panel[field] = scatter(flag, dtype=bool, missing=False)

    # Historical-record age proxy: 60 prior records, not exact listing age.
    # Count original records before volume/limit checks, including suspensions.
    recorded = scatter(np.ones(len(frame), dtype=bool), dtype=bool, missing=False)
    panel["ipo_eligible"] = np.cumsum(recorded, axis=0, dtype=np.int32) > 60
    del recorded

    for field in ["open", "high", "low", "close"]:
        _fill_prices(panel[field], int(STOP_FILL_DAYS))
    # Volume, amount, VWAP, caps, genuine endpoints and flags are never filled.
    ret = np.full(shape, np.nan)
    valid_return = np.isfinite(panel["quote_close"][1:]) & np.isfinite(panel["quote_close"][:-1])
    np.divide(panel["quote_close"][1:], panel["quote_close"][:-1], out=ret[1:], where=valid_return)
    ret[1:][valid_return] -= 1
    panel["ret"] = ret

    benchmark = pd.read_parquet(DATA_RAW / "index_500.parquet")
    benchmark["trade_date"] = _dates(benchmark["trade_date"], "index_500.parquet")
    benchmark = benchmark[benchmark["trade_date"].between(start, end)].copy()
    _unique(benchmark, ["trade_date"], "index_500.parquet")
    benchmark = benchmark.set_index("trade_date").reindex(dates)
    for field in ["open", "close"]:
        values = benchmark[field].astype(float).to_numpy(copy=True)
        values[~np.isfinite(values) | (values <= 0)] = np.nan
        panel[f"benchmark_{field}"] = np.broadcast_to(values[:, None], shape).copy()
    panel["panel_schema_version"] = np.array(2, dtype=np.int16)

    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(DATA_PROCESSED / "panel.npz", **panel)
    np.save(DATA_PROCESSED / "dates.npy", dates.to_numpy(dtype="datetime64[ns]"))
    np.save(DATA_PROCESSED / "stocks.npy", stocks.to_numpy(dtype=str))
    print(f"Saved schema 2: {shape[0]} calendar dates, {shape[1]} stocks; "
          f"{panel['quote_valid'].sum():,} real quotes. Historical prices retained from {dates[0].date()}.")


if __name__ == "__main__":
    main()
