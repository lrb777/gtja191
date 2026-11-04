"""Integration regressions for Step1 genuine quote endpoints and history."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATES = pd.bdate_range("2014-10-01", periods=80)


def make_quotes(adj=2.0):
    return pd.DataFrame({
        "ts_code": "AAA", "trade_date": DATES,
        "open": 10.8, "high": 10.9, "low": 10.7, "close": 10.8,
        "vol": 100.0, "amount": 108.0, "adj_factor": adj,
        "up_limit": 11.88, "down_limit": 9.72,
        "total_mv": 10000.0, "circ_mv": 5000.0,
    })


@pytest.fixture
def preprocess(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(PROJECT_ROOT))
    spec = importlib.util.spec_from_file_location(
        "preprocess_quote_regression", PROJECT_ROOT / "scripts" / "step1_preprocess.py"
    )
    step1 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(step1)
    calls = 0

    def run(frame=None, calendar=None, circ=None, index_missing=(),
            omit_calendar=False, fill_days=5, start=0, end=79):
        nonlocal calls
        location = tmp_path / str(calls)
        calls += 1
        raw_dir = location / "raw"
        processed_dir = location / "processed"
        raw_dir.mkdir(parents=True)
        frame = make_quotes() if frame is None else frame.copy()
        frame.to_parquet(raw_dir / "stock_daily.parquet", index=False)
        if not omit_calendar:
            pd.DataFrame({"trade_date": DATES if calendar is None else calendar}).to_csv(
                raw_dir / "trade_dates.csv", index=False
            )
        if circ is not None:
            circ.to_parquet(raw_dir / "circ_mv.parquet", index=False)
        pd.DataFrame({"trade_date": DATES, "open": 5000.0, "close": 5001.0}).drop(
            index=list(index_missing)
        ).to_parquet(raw_dir / "index_500.parquet", index=False)
        monkeypatch.setattr(step1, "DATA_RAW", raw_dir)
        monkeypatch.setattr(step1, "DATA_PROCESSED", processed_dir)
        monkeypatch.setattr(step1, "DATA_START", str(DATES[start].date()))
        monkeypatch.setattr(step1, "DATA_END", str(DATES[end].date()))
        monkeypatch.setattr(step1, "STOP_FILL_DAYS", fill_days)
        step1.main()
        with np.load(processed_dir / "panel.npz") as saved:
            panel = {field: saved[field].copy() for field in saved.files}
        dates = pd.DatetimeIndex(np.load(processed_dir / "dates.npy"))
        stocks = np.load(processed_dir / "stocks.npy").tolist()
        return panel, dates, stocks

    return run


def test_full_history_schema_and_ipo_age_are_separate(preprocess):
    quotes = make_quotes()
    quotes.loc[:9, ["vol", "amount"]] = 0.0
    panel, dates, stocks = preprocess(quotes)
    assert dates.equals(DATES)
    assert stocks == ["AAA"]
    assert panel["panel_schema_version"].shape == ()
    assert panel["panel_schema_version"].dtype == np.dtype("int16")
    assert panel["panel_schema_version"].item() == 2
    assert panel["quote_valid"].dtype == np.dtype(bool)
    assert panel["ipo_eligible"].dtype == np.dtype(bool)
    assert not panel["ipo_eligible"][:60].any()
    assert panel["ipo_eligible"][60:].all()  # 60 prior raw records, including zero-volume days.
    assert np.isfinite(panel["quote_close"][10:60]).all()  # Warmup history was not deleted.


def test_raw_price_limit_flags_include_one_price_board_without_deleting_history(preprocess):
    quotes = make_quotes()
    quotes.loc[62, ["open", "close", "high", "low", "amount", "up_limit"]] = [11, 11, 11, 11, 110, 11]
    quotes.loc[63, ["open", "close", "high", "low", "amount", "down_limit"]] = [9, 9, 9, 9, 90, 9]
    quotes.loc[64, ["open", "close", "high", "amount"]] = [10.8, 10.9, 11, 109]
    panel, _, _ = preprocess(quotes)
    assert panel["is_limit_up"][62, 0]
    assert panel["is_limit_down"][63, 0]
    assert panel["quote_close"][62, 0] == 22
    assert panel["quote_close"][63, 0] == 18
    assert panel["quote_valid"][62:65, 0].all()
    assert panel["ipo_eligible"][62:65, 0].all()
    assert not panel["is_limit_up"][64, 0]  # Adjusted 21.8 is not compared with raw 11.88.
    assert panel["quote_close"][64, 0] == pytest.approx(21.8)
    assert panel["ret"][63, 0] == pytest.approx(18 / 22 - 1)


def test_short_and_long_gaps_only_fill_factor_prices(preprocess):
    quotes = make_quotes().drop(index=list(range(65, 73)))
    panel, dates, _ = preprocess(quotes)
    assert len(dates) == 80  # Dates with no stock quote still exist in the calendar.
    for field in ["open", "high", "low", "close"]:
        np.testing.assert_allclose(panel[field][65:70, 0], panel[field][64, 0])
        assert np.isnan(panel[field][70:73, 0]).all()
    for field in ["quote_open", "quote_close", "vol", "amount", "vwap", "total_mv", "circ_mv"]:
        assert np.isnan(panel[field][65:73, 0]).all()
    assert not panel["quote_valid"][65:73, 0].any()
    assert np.isnan(panel["ret"][65:74, 0]).all()  # No fake zero returns or cross-gap one-day return.
    assert panel["ret"][74, 0] == 0


def test_zero_volume_cannot_supply_quote_endpoints_or_real_returns(preprocess):
    quotes = make_quotes()
    quotes.loc[65, ["vol", "amount"]] = 0
    panel, _, _ = preprocess(quotes)
    assert panel["close"][65, 0] == panel["close"][64, 0]
    assert np.isnan(panel["quote_open"][65, 0])
    assert np.isnan(panel["quote_close"][65, 0])
    assert not panel["quote_valid"][65, 0]
    assert panel["vol"][65, 0] == 0
    assert panel["amount"][65, 0] == 0
    assert np.isnan(panel["vwap"][65, 0])
    assert np.isnan(panel["ret"][65:67, 0]).all()


def test_open_and_close_endpoint_validity_is_independent(preprocess):
    quotes = make_quotes()
    quotes.loc[65, "open"] = np.nan
    quotes.loc[66, "adj_factor"] = 0
    panel, _, _ = preprocess(quotes)
    assert np.isnan(panel["quote_open"][65, 0])
    assert panel["quote_close"][65, 0] == 21.6
    assert not panel["quote_valid"][65, 0]
    assert panel["ret"][65, 0] == 0  # Close-to-close return does not require a valid open.
    assert np.isnan(panel["quote_open"][66, 0])
    assert np.isnan(panel["quote_close"][66, 0])
    assert not panel["quote_valid"][66, 0]


def test_embedded_market_cap_is_authoritative(preprocess):
    quotes = make_quotes()
    quotes.loc[65, "circ_mv"] = np.nan
    external = quotes[["ts_code", "trade_date", "circ_mv"]].copy()
    external["circ_mv"] = 9999
    external = pd.concat([external, external], ignore_index=True)
    panel, _, _ = preprocess(quotes, circ=external)
    assert panel["circ_mv"][64, 0] == 5000
    assert np.isnan(panel["circ_mv"][65, 0])  # Neither external replacement nor forward fill.


def test_external_market_cap_is_optional_and_never_filled(preprocess):
    quotes = make_quotes().drop(columns="circ_mv")
    external = quotes[["ts_code", "trade_date"]].copy()
    external["circ_mv"] = 4000
    external = external.drop(index=65)
    panel, _, _ = preprocess(quotes, circ=external)
    assert panel["circ_mv"][64, 0] == 4000
    assert np.isnan(panel["circ_mv"][65, 0])
    assert panel["quote_valid"][65, 0]  # Missing cap does not remove the real price history.


def test_missing_market_cap_emits_clear_warning(preprocess):
    with pytest.warns(UserWarning, match="circ_mv is unavailable"):
        panel, _, _ = preprocess(make_quotes().drop(columns="circ_mv"))
    assert np.isnan(panel["circ_mv"]).all()
    assert panel["quote_valid"].all()


def test_duplicate_raw_quotes_fail_before_stock_age_can_be_inflated(preprocess):
    quotes = make_quotes()
    quotes = pd.concat([quotes, quotes.iloc[[10]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate.*ts_code.*trade_date"):
        preprocess(quotes)


def test_duplicate_external_market_cap_keys_fail(preprocess):
    quotes = make_quotes().drop(columns="circ_mv")
    external = quotes[["ts_code", "trade_date"]].copy()
    external["circ_mv"] = 4000
    external = pd.concat([external, external.iloc[[10]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate.*ts_code.*trade_date"):
        preprocess(quotes, circ=external)


def test_missing_or_incomplete_calendar_fails(preprocess):
    with pytest.raises(FileNotFoundError, match="Trading calendar missing"):
        preprocess(omit_calendar=True)
    with pytest.raises(ValueError, match="calendar is missing raw quote dates"):
        preprocess(calendar=DATES.delete(65))


def test_benchmark_missing_quote_is_not_filled(preprocess):
    panel, _, _ = preprocess(index_missing=[65])
    for field in ["benchmark_open", "benchmark_close"]:
        assert np.isnan(panel[field][65, 0])
        assert np.isfinite(panel[field][64, 0])
        assert np.isfinite(panel[field][66, 0])


def test_data_range_and_zero_fill_configuration(preprocess):
    quotes = make_quotes().drop(index=65)
    panel, dates, _ = preprocess(quotes, start=20, end=70, fill_days=0)
    assert dates.equals(DATES[20:71])
    row = dates.get_loc(DATES[65])
    assert np.isnan(panel["close"][row, 0])
    assert np.isnan(panel["quote_close"][row, 0])
