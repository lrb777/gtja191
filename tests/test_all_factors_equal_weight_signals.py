"""Economic and integration checks for the all-factor equal-weight baseline."""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import types
import zipfile

import numpy as np
import pandas as pd
import pytest

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "scripts"))
import step6_all_factors_equal_weight_signals as signals


def read_rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def load_execution_reader(monkeypatch):
    """Load the real terminal parser without an SDK connection or order API."""
    package = types.ModuleType("gm")
    package.__path__ = []
    api = types.ModuleType("gm.api")
    package.api = api
    monkeypatch.setitem(sys.modules, "gm", package)
    monkeypatch.setitem(sys.modules, "gm.api", api)
    path = PROJECT / "backtests" / "goldminer" / "main.py"
    spec = importlib.util.spec_from_file_location("goldminer_contract_reader", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_historical_direction_uses_negative_ic_and_excludes_unfinished_labels():
    ic = np.zeros((20, 4), dtype=float)
    ic[:, 0] = np.arange(20, dtype=float) + 1
    ic[:, 1] = -0.2
    ic[:, 2] = 0.0
    ic[:, 3] = np.nan
    ic[2, 3] = -0.1
    direction, mean, count, start, end = signals.historical_directions(ic, 10, 4, 5, 3)
    assert (start, end) == (1, 5)
    np.testing.assert_array_equal(direction, [1, -1, 0, 0])
    np.testing.assert_allclose(mean[:3], [3.5, -0.2, 0.0])
    np.testing.assert_array_equal(count, [4, 4, 4, 1])

    # Rows at t-lag and all later rows must not affect a frozen direction.
    changed_future = ic.copy()
    changed_future[5:] = [-1e8, 1e8, 1e8, 1e8]
    other = signals.historical_directions(changed_future, 10, 4, 5, 3)
    for expected, actual in zip((direction, mean, count), other[:3]):
        np.testing.assert_allclose(actual, expected, equal_nan=True)

    # An observable historical change does affect the direction.
    changed_past = ic.copy()
    changed_past[4, 0] = -100.0
    assert signals.historical_directions(changed_past, 10, 4, 5, 3)[0][0] == -1


def test_zscore_does_not_overflow_and_retains_zero_contribution_of_constants():
    raw = np.array([[1e308, -1e308, 5e307, -5e307, np.nan],
                    [7.0, 7.0, 7.0, 7.0, 7.0]])
    with np.errstate(over="raise", invalid="raise"):
        score, sample, coverage, diagnostic = signals.compose_equal_weight(
            raw, np.ones(5, dtype=bool), [-1, 1])
    expected = -np.array([1.0, -1.0, 0.5, -0.5]) / np.sqrt(0.625) / 2
    np.testing.assert_allclose(score[:4], expected)
    assert score[4] == 0.0
    assert np.isfinite(score).all()
    assert sample.all()
    np.testing.assert_allclose(coverage, [1, 1, 1, 1, 0.5])
    assert diagnostic == [{"finite_stocks": 4, "status": "ok"},
                          {"finite_stocks": 5, "status": "constant"}]


def test_missing_exposures_keep_fixed_factor_divisor_and_coverage_rule():
    raw = np.array([[1.0, 3.0, 5.0, np.nan],
                    [np.nan, 7.0, 7.0, np.nan],
                    [np.nan, np.nan, 9.0, np.nan],
                    [np.nan, np.nan, np.nan, np.inf]])
    score, sample, coverage, diagnostic = signals.compose_equal_weight(
        raw, np.ones(4, dtype=bool), [1, 1, -1, 1])
    np.testing.assert_array_equal(sample, [False, True, True, False])
    np.testing.assert_allclose(coverage, [0.25, 0.5, 0.75, 0.0])
    # Only the first factor contributes; the divisor stays four for both stocks.
    np.testing.assert_allclose(score[1:3], [-0.25, 0.25])
    assert np.isnan(score[[0, 3]]).all()
    assert [row["status"] for row in diagnostic] == [
        "ok", "constant", "too_few_values", "too_few_values"]


def test_ineligible_extreme_does_not_enter_cross_section_statistics():
    raw = np.array([[1.0, 3.0, 1e200, np.nan], [1.0, 3.0, 1e200, 4.0]])
    score, sample, _, diagnostic = signals.compose_equal_weight(
        raw, [True, True, False, True], [1, 1], min_coverage=1.0)
    np.testing.assert_array_equal(sample, [True, True, False, False])
    np.testing.assert_allclose(score[:2], [-1, 1])
    assert np.isnan(score[2:]).all()
    assert all(row["finite_stocks"] == 2 for row in diagnostic)


def test_undefined_factor_direction_is_not_silently_dropped():
    with pytest.raises(ValueError, match="历史方向"):
        signals.compose_equal_weight([[1, 2], [3, 4]], [True, True], [1, 0])


@pytest.fixture
def tiny_project(tmp_path, monkeypatch):
    """Two five-day cycles with causal masks and a later residual holding."""
    processed, raw_dir, reference = (tmp_path / name for name in ("processed", "raw", "reference"))
    for folder in (processed, raw_dir, reference):
        folder.mkdir()
    (raw_dir / "申万一级行业分类_最新版.csv").write_text(
        "ts_code,name,industry\n000001.SZ,A,bank\n", encoding="utf-8")
    dates = pd.bdate_range("2020-12-07", periods=40).to_numpy()
    days = np.asarray(dates, dtype="datetime64[D]").astype(str)
    stocks = np.array([f"{j:06d}.SZ" for j in range(1, 9)])
    np.save(processed / "dates.npy", dates)
    np.save(processed / "stocks.npy", stocks)
    shape = (len(dates), len(stocks))
    quote_close = np.full(shape, 10.0)
    quote_valid = np.ones(shape, dtype=bool)
    # D has an unavailable exit price, but it was knowable and tradable at T.
    quote_close[25, 3] = np.nan
    quote_valid[25, 3] = False
    np.savez_compressed(processed / "panel.npz", quote_close=quote_close,
                        quote_valid=quote_valid, ipo_eligible=np.ones(shape, dtype=bool),
                        circ_mv=np.full(shape, 1000.0))
    factors = ["alpha01", "alpha02", "alpha03"]
    columns = factors + ["alpha30", "alpha138"]
    (processed / "daily_ic_columns.json").write_text(json.dumps(columns), encoding="utf-8")
    ic = np.tile([0.1, -0.2, 0.3, np.nan, np.nan], (len(dates), 1))
    np.save(processed / "ic_h5.npy", ic)
    values = {name: np.zeros(shape) for name in factors}
    values["alpha01"][20] = [10, 20, 30, 40, 1000, 2000, 3000, np.nan]
    values["alpha02"][20] = [40, 30, 20, 10, -1000, -2000, -3000, np.nan]
    values["alpha01"][25] = [40, 10, 30, 0, 1000, 2000, 3000, np.nan]
    values["alpha02"][25] = [10, 40, 20, 0, -1000, -2000, -3000, np.nan]
    # H is finite on one factor only, below the 50% coverage threshold.
    values["alpha03"][:, 7] = 0.0
    loaded_factors = []

    class FakeCache:
        metadata = {"fingerprint": "a" * 64}

        def __init__(self):
            self.shape = shape

        def load_artifact(self, name):
            return processed / name

        def load_factor(self, name):
            loaded_factors.append(name)
            return values[name]

    cache = FakeCache()
    manifest = {"raw_cache_fingerprint": cache.metadata["fingerprint"],
                "factor_names": factors, "factor_count": len(factors),
                "holding_days": 5, "min_coverage": 0.5}
    (reference / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    schedule = []
    for period, t in ((7, 20), (8, 25)):
        schedule.append({"period_id": period, "signal_date": days[t],
                         "entry_date": days[t+1], "exit_order_date": days[t+5],
                         "exit_date": days[t+6], "target_count": 2, "factor": "style_neutral"})
    pd.DataFrame(schedule).to_csv(reference / "schedules.csv", index=False)
    flag_rows = []
    for t in (20, 21, 25, 26, 30):
        for i, stock in enumerate(stocks):
            flag_rows.append({"trade_date": days[t], "ts_code": stock,
                              "is_suspended": int(t == 25 and i == 3),
                              "is_st": int(i == 4), "limit_status": 0,
                              "is_open_limit": 0, "listed_trading_days": 500})
    pd.DataFrame(flag_rows).to_parquet(raw_dir / "stock_flags.parquet", index=False)
    monkeypatch.setattr(signals, "DATA_PROCESSED", processed)
    monkeypatch.setattr(signals, "DATA_RAW", raw_dir)
    monkeypatch.setattr(signals, "_load_cache", lambda *args: cache)
    monkeypatch.setattr(signals, "_validate_axes", lambda *args: None, raising=False)
    monkeypatch.setattr(signals, "_industry_mapping", lambda names: (
        np.array([0, 0, 1, 1, 1, -1, 1, 1]), 2))
    styles = np.zeros((3, *shape))
    styles[:, :, 6] = np.nan
    monkeypatch.setattr(signals, "_style_panel", lambda *args: styles)
    return dict(processed=processed, reference=reference, dates=days, stocks=stocks,
                factors=factors, loaded_factors=loaded_factors, cache=cache,
                output=tmp_path / "signals", work=tmp_path / "work")


def run_tiny(fixture, *extra, candidate_n=3):
    args = ["--reference-dir", str(fixture["reference"]),
            "--output-dir", str(fixture["output"]),
            "--work-dir", str(fixture["work"]), "--top-n", "2",
            "--min-ic-days", "2", "--ic-lookback", "10"]
    if candidate_n is not None:
        args += ["--candidate-n", str(candidate_n)]
    signals.main([*args, *extra])


def test_end_to_end_output_is_accepted_by_real_goldminer_reader(tiny_project, monkeypatch):
    f = tiny_project
    run_tiny(f)
    execution = load_execution_reader(monkeypatch)
    days, cycles = execution.load_signal_cycles(f["output"])
    assert len(cycles) == 2
    assert [cycle["period"] for cycle in cycles] == [7, 8]
    assert days == f["dates"][20:32].tolist()
    first, second = cycles
    assert (first["signal"], first["entry"], first["exit"], first["next_open"]) == tuple(
        f["dates"][[20, 21, 25, 26]])
    assert first["candidates"] == ["SZSE.000004", "SZSE.000003", "SZSE.000002"]
    assert second["candidates"] == ["SZSE.000001", "SZSE.000003", "SZSE.000002"]
    assert all(cycle["target_count"] == 2 for cycle in cycles)
    assert f["loaded_factors"] == f["factors"]

    diagnostics = read_rows(f["output"] / "sample_diagnostics.csv")
    assert [int(row["sample_stocks"]) for row in diagnostics] == [4, 3]
    directions = read_rows(f["output"] / "factor_directions.csv")
    assert {row["factor"]: int(row["direction"]) for row in directions} == {
        "alpha01": 1, "alpha02": -1, "alpha03": 1}
    manifest = json.loads((f["output"] / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["n_factors"] == 3
    assert manifest["sample_uses_future_returns"] is False
    assert manifest["target_row_count"] == 6
    assert manifest["candidate_n"] == 3
    assert manifest["top_n"] == 2

    entry_flags = read_rows(f["output"] / "entry_flags.csv")
    exit_flags = read_rows(f["output"] / "exit_flags.csv")
    assert len(entry_flags) == 6
    assert len(exit_flags) == 8  # Four-stock union at each of the two exit dates.
    later_residual = [row for row in exit_flags if row["date"] == f["dates"][30]
                      and row["symbol"] == "SZSE.000004"]
    assert len(later_residual) == 1  # D is not a second-period target.
    assert "SZSE.000004" not in second["candidates"]

    # The real terminal parser detects manual corruption of a published signal.
    path = f["output"] / "targets.csv"
    path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256"):
        execution.load_signal_cycles(f["output"])


def test_scratch_resume_reuses_finished_factors(tiny_project):
    f = tiny_project
    indices = np.array([20, 25])
    matrix = signals._sample_matrix(f["cache"], f["factors"], indices, f["stocks"], f["work"])
    expected = np.asarray(matrix).copy()
    assert f["loaded_factors"] == f["factors"]
    del matrix
    f["loaded_factors"].clear()
    resumed = signals._sample_matrix(f["cache"], f["factors"], indices, f["stocks"], f["work"])
    np.testing.assert_allclose(resumed, expected, equal_nan=True)
    assert f["loaded_factors"] == []


def test_scratch_resume_reloads_only_unfinished_factor_prefix(tiny_project):
    f = tiny_project
    indices = np.array([20, 25])
    matrix = signals._sample_matrix(f["cache"], f["factors"], indices, f["stocks"], f["work"])
    expected = np.asarray(matrix).copy()
    matrix[1:] = np.nan
    matrix.flush()
    state_path = next(f["work"].glob("all_equal_samples_*.json"))
    state = json.loads(state_path.read_text(encoding="utf-8"))
    state["completed_factors"] = f["factors"][:1]
    state_path.write_text(json.dumps(state), encoding="utf-8")
    del matrix
    f["loaded_factors"].clear()
    resumed = signals._sample_matrix(f["cache"], f["factors"], indices, f["stocks"], f["work"])
    np.testing.assert_allclose(resumed, expected, equal_nan=True)
    assert f["loaded_factors"] == f["factors"][1:]


def test_default_candidate_count_equals_top_n(tiny_project, monkeypatch):
    f = tiny_project
    run_tiny(f, candidate_n=None)
    execution = load_execution_reader(monkeypatch)
    _, cycles = execution.load_signal_cycles(f["output"])
    assert all(len(cycle["candidates"]) == cycle["target_count"] == 2 for cycle in cycles)
    manifest = json.loads((f["output"] / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["candidate_n"] == manifest["top_n"] == 2
    assert manifest["target_row_count"] == 4


def test_unknown_direction_stops_before_publishing_signals(tiny_project):
    f = tiny_project
    path = f["processed"] / "ic_h5.npy"
    ic = np.load(path)
    ic[:, 1] = 0.0
    np.save(path, ic)
    with pytest.raises(ValueError, match="alpha02"):
        run_tiny(f)
    assert not f["output"].exists()
    assert f["loaded_factors"] == []


def test_subrange_keeps_original_direction_refresh_phase(tiny_project, monkeypatch):
    f = tiny_project
    path = f["processed"] / "ic_h5.npy"
    ic = np.load(path)
    # These observations would change a refresh at t=25, but not the proper
    # t=20 refresh that remains in effect for the second cycle.
    ic[15:20, 0] = -100
    ic[15:20, 1] = 100
    np.save(path, ic)
    run_tiny(f, "--start", str(f["dates"][25]))
    execution = load_execution_reader(monkeypatch)
    _, cycles = execution.load_signal_cycles(f["output"])
    assert len(cycles) == 1 and cycles[0]["period"] == 8
    assert cycles[0]["candidates"] == ["SZSE.000001", "SZSE.000003", "SZSE.000002"]
    direction = read_rows(f["output"] / "factor_directions.csv")
    assert {row["direction_date"] for row in direction} == {f["dates"][20]}
    assert {row["factor"]: int(row["direction"]) for row in direction} == {
        "alpha01": 1, "alpha02": -1, "alpha03": 1}


def test_output_failure_never_publishes_partial_signal_folder(tiny_project, monkeypatch):
    f = tiny_project

    def cannot_write_flags(*args):
        raise OSError("simulated full destination")

    monkeypatch.setattr(signals, "_write_flags", cannot_write_flags)
    with pytest.raises(OSError, match="simulated full destination"):
        run_tiny(f)
    assert not f["output"].exists()


def axis_fixture(tmp_path):
    dates = pd.bdate_range("2021-01-04", periods=3).to_numpy()
    stocks = np.array(["000001.SZ", "000002.SZ"])
    np.save(tmp_path / "dates.npy", dates)
    np.save(tmp_path / "stocks.npy", stocks)
    np.savez(tmp_path / "panel.npz", quote_valid=np.ones((3, 2), dtype=bool))
    specs = []
    for name in ("dates.npy", "stocks.npy", "panel.npz"):
        path = tmp_path / name
        spec = {"name": name, "size": path.stat().st_size}
        if name.endswith(".npy"):
            spec["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        else:
            with zipfile.ZipFile(path) as archive:
                spec["members"] = [dict(name=row.filename, size=row.file_size, crc32=row.CRC)
                                   for row in archive.infolist()]
        specs.append(spec)
    cache = types.SimpleNamespace(shape=(3, 2), metadata={"identity": {"inputs": specs}})
    return cache, dates, stocks


def test_axis_identity_detects_same_shape_stock_reordering(tmp_path):
    cache, dates, stocks = axis_fixture(tmp_path)
    signals._validate_axes(cache, tmp_path, dates, stocks)
    np.save(tmp_path / "stocks.npy", stocks[::-1])
    with pytest.raises(ValueError, match="轴身份"):
        signals._validate_axes(cache, tmp_path, dates, stocks[::-1])


def test_axis_identity_detects_panel_member_change_without_decompression(tmp_path):
    cache, dates, stocks = axis_fixture(tmp_path)
    replacement = np.ones((3, 2), dtype=bool)
    replacement[1, 0] = False
    np.savez(tmp_path / "panel.npz", quote_valid=replacement)
    # An uncompressed .npz of the same shape retains the overall file size.
    assert (tmp_path / "panel.npz").stat().st_size == cache.metadata["identity"]["inputs"][-1]["size"]
    with pytest.raises(ValueError, match="面板成员"):
        signals._validate_axes(cache, tmp_path, dates, stocks)
