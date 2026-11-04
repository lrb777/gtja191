"""Regression tests for VWAP units and exactly one price adjustment.

Use actual parquet input/output through Step1.main(), without production data.
The synthetic raw convention is volume in lots and amount in thousands: the
raw per-share price is amount / volume * 10.
"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def run_preprocess(tmp_path, monkeypatch):
    """Run a fresh Step1 module with every input/output path redirected."""
    monkeypatch.syspath_prepend(str(PROJECT_ROOT))
    spec = importlib.util.spec_from_file_location(
        "vwap_step1_under_test", PROJECT_ROOT / "scripts" / "step1_preprocess.py"
    )
    step1 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(step1)
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    raw_dir.mkdir()
    processed_dir.mkdir()
    dates = pd.bdate_range("2014-10-01", periods=80)
    monkeypatch.setattr(step1, "DATA_RAW", raw_dir)
    monkeypatch.setattr(step1, "DATA_PROCESSED", processed_dir)
    monkeypatch.setattr(step1, "DATA_START", str(dates[0].date()))
    monkeypatch.setattr(step1, "DATA_END", str(dates[-1].date()))
    monkeypatch.setattr(step1, "STOP_FILL_DAYS", 5)

    def run(adjustments, zero_volume_day=None):
        adjustments = np.broadcast_to(np.asarray(adjustments, dtype=float), (80,))
        stock = pd.DataFrame(
            {
                "ts_code": "VWAP_TEST",
                "trade_date": dates,
                "open": 10.8,
                "high": 10.9,
                "low": 10.7,
                "close": 10.8,
                "vol": 100.0,
                "amount": 108.0,
                "adj_factor": adjustments,
                "up_limit": 11.88,
                "down_limit": 9.72,
                "total_mv": 10000.0,
                "circ_mv": 5000.0,
            }
        )
        calendar = stock.copy()
        calendar["ts_code"] = "CALENDAR"
        calendar["adj_factor"] = 1.0
        if zero_volume_day is not None:
            # Keep a positive amount deliberately, so a missing zero-volume
            # guard would yield infinity before the row's liquidity filter.
            stock.loc[zero_volume_day, "vol"] = 0.0
        pd.concat([stock, calendar], ignore_index=True).to_parquet(
            raw_dir / "stock_daily.parquet", index=False
        )
        pd.DataFrame(
            {"trade_date": dates, "open": 5000.0, "close": 5001.0}
        ).to_parquet(raw_dir / "index_500.parquet", index=False)
        pd.DataFrame({"trade_date": dates}).to_csv(raw_dir / "trade_dates.csv", index=False)
        step1.main()
        with np.load(processed_dir / "panel.npz") as saved:
            panel = {field: saved[field].copy() for field in saved.files}
        output_dates = pd.to_datetime(
            np.load(processed_dir / "dates.npy", allow_pickle=True)
        )
        stocks = np.load(processed_dir / "stocks.npy").tolist()
        raw_at_output_dates = stock.set_index("trade_date").loc[output_dates]
        return panel, output_dates, stocks.index("VWAP_TEST"), raw_at_output_dates

    return run


def assert_valid_vwap_scaling(panel, column, raw):
    """Compare saved values with independently defined raw unit conversion."""
    expected_vwap = raw["amount"] / raw["vol"] * 10 * raw["adj_factor"]
    np.testing.assert_allclose(panel["vwap"][:, column], expected_vwap, rtol=1e-12)
    np.testing.assert_allclose(panel["vol"][:, column], raw["vol"] / raw["adj_factor"])
    np.testing.assert_allclose(panel["amount"][:, column], raw["amount"])
    np.testing.assert_allclose(panel["low"][:, column], raw["low"] * raw["adj_factor"])
    np.testing.assert_allclose(panel["high"][:, column], raw["high"] * raw["adj_factor"])
    assert np.all(panel["vwap"][:, column] >= panel["low"][:, column])
    assert np.all(panel["vwap"][:, column] <= panel["high"][:, column])


@pytest.mark.parametrize("adj", [0.5, 1.0, 2.0])
def test_vwap_uses_exactly_one_adjustment(run_preprocess, adj):
    panel, dates, column, raw = run_preprocess(adj)
    assert len(dates) == 80  # Indicator warmup history is now retained.
    assert_valid_vwap_scaling(panel, column, raw)
    if adj == 2.0:
        # Original failure: 108 / (100 / 2) * 10 * 2 = 43.2.
        # Correct price: 108 / 100 * 10 * 2 = 21.6.
        assert panel["vwap"][0, column] == pytest.approx(21.6)
        assert panel["vwap"][0, column] != pytest.approx(43.2)


def test_vwap_uses_each_dates_adjustment_factor(run_preprocess):
    adjustments = np.tile([0.5, 1.0, 2.0, 1.5], 20)
    panel, _, column, raw = run_preprocess(adjustments)
    assert raw["adj_factor"].nunique() == 4
    assert_valid_vwap_scaling(panel, column, raw)
    np.testing.assert_allclose(panel["vwap"][:4, column], [5.4, 10.8, 21.6, 16.2])


def test_zero_volume_quote_has_missing_vwap_without_forward_fill(run_preprocess):
    panel, dates, column, raw = run_preprocess(2.0, zero_volume_day=65)
    zero_day = raw.index[raw["vol"] == 0][0]
    row = dates.get_loc(zero_day)
    # Keep the genuine zero-volume record; no synthetic turnover or endpoint.
    for field in ["vwap", "quote_open", "quote_close"]:
        assert np.isnan(panel[field][row, column])
    assert panel["vol"][row, column] == 0
    assert panel["amount"][row, column] == raw.loc[zero_day, "amount"]
    assert not panel["quote_valid"][row, column]
    assert np.isnan(panel["ret"][row:row + 2, column]).all()
    assert not np.isinf(panel["vwap"]).any()
    assert panel["vwap"][row - 1, column] == pytest.approx(21.6)
    assert panel["vwap"][row + 1, column] == pytest.approx(21.6)
    np.testing.assert_allclose(
        panel["vwap"][np.arange(len(dates)) != row, column], 21.6
    )
