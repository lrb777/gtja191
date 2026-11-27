"""Small, offline integration checks for the four independent research stages.

Only the raw-factor cache is faked. Prices, flags, industry and benchmark inputs
are real small files, and the numerical oracle calls the extracted legacy model.
"""
from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import types

import numpy as np
import pandas as pd
import pytest

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from src.data.panel_utils import build_forward_returns
from src.strategy import style_neutral_model as model
from src.strategy import style_neutral_pipeline as pipeline
from src.strategy import style_neutral_store as store


def _rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _count_kernel_calls(function, action, on_call=None):
    """Count real calls without changing the recorded source-code fingerprint."""
    count = 0

    def profile(frame, event, argument):
        nonlocal count
        if event == "call" and frame.f_code is function.__code__:
            count += 1
            if on_call is not None:
                on_call(frame)

    previous = sys.getprofile()
    sys.setprofile(profile)
    try:
        action()
    finally:
        sys.setprofile(previous)
    return count


@pytest.fixture
def tiny_project(monkeypatch):
    # Keep every byte on the writable workspace, including pytest scratch.
    with tempfile.TemporaryDirectory(prefix=".pipeline-test-", dir=PROJECT / "tests") as temporary:
        root = Path(temporary).resolve()
        raw, processed = root / "raw", root / "processed"
        raw.mkdir()
        processed.mkdir()
        rng = np.random.default_rng(10472)
        dates = pd.bdate_range("2020-11-02", periods=95).to_numpy()
        days = dates.astype("datetime64[D]").astype(str)
        stocks = np.array([f"{i:06d}.SZ" for i in range(1, 121)])
        shape = (len(dates), len(stocks))
        close = 20 * np.exp(np.cumsum(rng.normal(0.0003, 0.012, shape), axis=0))
        open_ = close * np.exp(rng.normal(0, 0.004, shape))
        eligible = np.ones(shape, dtype=bool)
        quote_valid = np.ones(shape, dtype=bool)
        quote_valid[45, 4] = False
        eligible[50, 5] = False
        panel = dict(quote_open=open_, quote_close=close, quote_valid=quote_valid,
                     ipo_eligible=eligible,
                     circ_mv=np.exp(rng.normal(10, 1, shape)),
                     panel_schema_version=np.array(2, dtype=np.int64))
        np.save(processed / "dates.npy", dates)
        np.save(processed / "stocks.npy", stocks)
        np.savez_compressed(processed / "panel.npz", **panel)
        pd.DataFrame({"ts_code": np.delete(stocks, 3),
                      "name": [f"stock-{i}" for i in range(len(stocks) - 1)],
                      "industry": np.delete(np.array([f"group-{i % 3}" for i in range(len(stocks))]), 3),
                      }).to_csv(raw / "申万一级行业分类_最新版.csv", index=False)
        flags = pd.DataFrame({
            "trade_date": np.repeat(days, len(stocks)),
            "ts_code": np.tile(stocks, len(days)),
            "is_suspended": np.tile(np.arange(len(stocks)) == 2, len(days)).astype(int),
            "is_st": np.tile(np.arange(len(stocks)) == 1, len(days)).astype(int),
            "limit_status": 0, "is_open_limit": 0, "listed_trading_days": 500,
        })
        flags.to_parquet(raw / "stock_flags.parquet", index=False)
        pd.DataFrame({"trade_date": days[0], "con_code": stocks,
                      "index_code": "000905.SH", "weight": 100 / len(stocks),
                      }).to_parquet(raw / "index_weight_000905.parquet", index=False)
        factors = ["alpha01", "alpha02", "alpha03", "alpha04"]
        values = {name: rng.normal(size=shape) for name in factors[:3]}
        values["alpha04"] = values["alpha01"].copy()  # Deliberately rank deficient.
        for name in factors[:3]:
            values[name][:, 0] = np.nan
        values["alpha02"][:, 6] = np.nan
        values["alpha03"][:, 7] = np.inf
        (processed / "daily_ic_columns.json").write_text(
            json.dumps([*factors, "alpha30", "alpha138"]), encoding="utf-8")
        loaded = []

        class FakeCache:
            metadata = {"fingerprint": "a" * 64}

            def __init__(self):
                self.shape = shape

            def load_artifact(self, name):
                return processed / name

            def load_factor(self, name):
                loaded.append(name)
                return values[name]

        cache = FakeCache()
        monkeypatch.setattr(model, "DATA_RAW", raw)
        monkeypatch.setattr(model, "DATA_PROCESSED", processed)
        monkeypatch.setattr(model, "_load_raw_cache", lambda: cache)
        yield types.SimpleNamespace(root=root, raw=raw, processed=processed,
                                    dates=dates, days=days, stocks=stocks, panel=panel,
                                    factors=factors, values=values, loaded=loaded, cache=cache,
                                    exposures=root / "exposures", returns=root / "returns",
                                    alpha=root / "alpha", weights=root / "weights",
                                    work=root / "work")


def _step1(fixture, output=None, **kwargs):
    parameters = dict(history_start="2020-11-02", start="2021-01-04",
                      end=str(fixture.days[-1]), max_periods=2)
    parameters.update(kwargs)
    return pipeline.step1_exposures(output or fixture.exposures, fixture.work, **parameters)


def _run_all(fixture, *, window=3):
    _step1(fixture)
    pipeline.step2_factor_returns(fixture.exposures, fixture.returns)
    pipeline.step3_predict_alpha(fixture.exposures, fixture.returns, fixture.alpha, window=window)
    pipeline.step4_weights(fixture.exposures, fixture.alpha, fixture.weights, max_weight=0.02)


def _legacy_oracle(fixture):
    """Replay the original loop with exactly its small-fixture parameters."""
    days, stocks = fixture.days, fixture.stocks
    eligible = fixture.panel["quote_valid"] & fixture.panel["ipo_eligible"]
    industry, count = model._industry_mapping(stocks)
    dummy = model._dummy_matrix(industry, count)
    styles = model._style_panel(fixture.panel, eligible)
    forward = build_forward_returns(fixture.panel, model.HOLDING_DAYS, dates=fixture.dates)
    tradeable = model._load_flags(set(days))
    indices = store.read_npz(fixture.exposures, "context.npz")["indices"]
    targets = store.read_npz(fixture.exposures, "context.npz")["target_indices"]
    raw = np.stack([fixture.values[name] for name in fixture.factors])
    benchmark = model._load_index_weights()
    factor_returns, controls, exposures, predictions, weights = [], [], {}, {}, {}
    previous = np.zeros(len(stocks))
    for t in indices:
        day = str(days[t])
        base = (eligible[t] & np.isin(stocks, list(tradeable.get(day, set())))
                & (industry >= 0) & np.isfinite(styles[:, t, :]).all(axis=0))
        exposure, base, coverage = model._factor_exposure(
            raw, len(fixture.factors), styles, dummy, base, t)
        exposures[day] = dict(exposure=exposure, base=base, coverage=coverage,
                              styles=styles[:, t, :].T)
        details = (None if exposure is None else model.fit_factor_return_details(
            exposure, base, forward, t, styles, dummy))
        if t in targets:
            history = np.asarray(factor_returns[-3:])
            mean = np.nanmean(history, axis=0)
            mean = np.where(np.isfinite(mean), mean, 0.0)
            alpha = np.full(len(stocks), np.nan)
            if exposure is not None:
                alpha[base] = exposure[base] @ mean
            predictions[day] = dict(alpha=alpha, mean_factor=mean)
            local = np.flatnonzero(base & np.isfinite(alpha)
                                   & np.isfinite(styles[:, t, :]).all(axis=0))
            result, status, _ = model._optimize_weights(
                alpha[local], styles[:, t, :].T[local], dummy[local],
                model._benchmark_weights(benchmark, day, stocks)[local],
                previous[local], day, 0.02)
            assert status == "ok", "The fixture must yield two actual optimizer solutions"
            previous = np.zeros(len(stocks))
            previous[local] = result
            weights[day] = previous.copy()
        successful = details is not None and details["factor_returns"] is not None
        legacy_return = (None if exposure is None else model._factor_return(
            exposure, base, forward, t, styles, dummy))
        if successful:
            np.testing.assert_array_equal(details["factor_returns"], legacy_return)
        factor_returns.append(legacy_return if legacy_return is not None else
                              np.full(len(fixture.factors), np.nan))
        controls.append(details["control_returns"] if successful else
                        np.full(1 + dummy.shape[1] + len(model.STYLE_NAMES), np.nan))
    return types.SimpleNamespace(indices=indices, targets=targets, styles=styles,
                                 industry=industry, dummy=dummy, exposures=exposures,
                                 returns=np.asarray(factor_returns), controls=np.asarray(controls),
                                 predictions=predictions, weights=weights)


def test_four_stages_match_legacy_kernels_and_preserve_controls(tiny_project):
    fixture = tiny_project
    _run_all(fixture)
    expected = _legacy_oracle(fixture)
    assert fixture.loaded == fixture.factors
    context = store.read_npz(fixture.exposures, "context.npz")
    np.testing.assert_array_equal(context["stocks"], fixture.stocks)
    np.testing.assert_array_equal(context["industry"], expected.industry)
    np.testing.assert_array_equal(context["dummy"], expected.dummy)
    assert len(expected.targets) == 2
    assert [row["date"] for row in _rows(fixture.exposures / "dates.csv")] == list(
        fixture.days[expected.indices])
    for day, reference in expected.exposures.items():
        artifact = store.read_npz(fixture.exposures, f"exposures/{day}.npz")
        np.testing.assert_array_equal(artifact["base"], reference["base"])
        np.testing.assert_allclose(artifact["coverage"], reference["coverage"])
        np.testing.assert_allclose(artifact["styles"], reference["styles"], equal_nan=True)
        if reference["exposure"] is not None:
            np.testing.assert_allclose(artifact["exposure"], reference["exposure"], atol=1e-13)
    np.testing.assert_allclose(store.read_npy(fixture.returns, "factor_returns.npy"),
                               expected.returns, equal_nan=True, atol=1e-13)
    np.testing.assert_allclose(store.read_npy(fixture.returns, "control_returns.npy"),
                               expected.controls, equal_nan=True, atol=1e-13)
    return_metadata = store.load_stage(fixture.returns)["extra"]
    assert return_metadata["factor_names"] == fixture.factors
    assert return_metadata["control_order"] == ["intercept", "industry_1", "industry_2",
                                                 *model.STYLE_NAMES]
    diagnostics = _rows(fixture.returns / "regression_diagnostics.csv")
    assert len(diagnostics) == len(expected.indices)
    assert any(row["status"] == "ok" for row in diagnostics)
    successful = [row for row in diagnostics if row["status"] == "ok"]
    assert all(int(row["rank"]) < 1 + expected.dummy.shape[1] + 3 + len(fixture.factors)
               for row in successful)
    for day, reference in expected.predictions.items():
        actual = store.read_npz(fixture.alpha, f"alpha/{day}.npz")
        for key in ("alpha", "mean_factor"):
            np.testing.assert_allclose(actual[key], reference[key], equal_nan=True, atol=1e-13)
    actual_weights = _rows(fixture.weights / "weights.csv")
    assert actual_weights
    for day, reference in expected.weights.items():
        actual = {row["local_symbol"]: float(row["weight"])
                  for row in actual_weights if row["date"] == day}
        wanted = {stock: value for stock, value in zip(fixture.stocks, reference) if value > 1e-8}
        assert actual.keys() == wanted.keys()
        np.testing.assert_allclose(list(actual.values()), [wanted[stock] for stock in actual], atol=1e-11)
    for folder in (fixture.exposures, fixture.returns, fixture.alpha, fixture.weights):
        manifest = store.load_stage(folder)
        assert manifest["complete"] and manifest["extra"]


def _copy_stage(source, destination, *, replace_arrays=None):
    """Create a fully verified alternate input, preserving its declared lineage."""
    original = store.open_stage(source)
    manifest = original.manifest
    state = store.begin_stage(destination, manifest["stage"], manifest["identity"],
                              upstream=manifest["upstream"])
    for name, descriptor in manifest["files"].items():
        if descriptor["kind"] == "npy":
            array = original.read_npy(name)
            if replace_arrays and name in replace_arrays:
                array = replace_arrays[name](array.copy())
            state.write_npy(name, array)
        elif descriptor["kind"] == "npz":
            state.write_npz(name, **original.read_npz(name))
        elif descriptor["kind"] == "json":
            state.write_json(name, json.loads(original.path_for(name).read_text(encoding="utf-8-sig")))
        elif descriptor["kind"] == "csv":
            state.write_csv(name, _rows(original.path_for(name)), descriptor["fields"])
        else:
            raise AssertionError(f"Unexpected small-fixture artifact type: {descriptor['kind']}")
    state.mark_complete(manifest.get("extra"))
    return destination


def test_prediction_only_uses_mature_labels_including_the_signal_day_boundary(tiny_project):
    fixture = tiny_project
    _step1(fixture)
    pipeline.step2_factor_returns(fixture.exposures, fixture.returns)
    pipeline.step3_predict_alpha(fixture.exposures, fixture.returns, fixture.alpha, window=3)
    context = store.read_npz(fixture.exposures, "context.npz")
    first = int(context["target_indices"][0])
    indices = context["indices"]
    baseline = store.read_npz(fixture.alpha, f"alpha/{fixture.days[first]}.npz")
    immature = indices + model.HOLDING_DAYS > first
    mature_at_signal = indices + model.HOLDING_DAYS == first
    assert immature.any() and mature_at_signal.sum() == 1

    def change_future(values):
        values[immature] = 1e7
        return values

    changed_future = _copy_stage(fixture.returns, fixture.root / "future-returns",
                                 replace_arrays={"factor_returns.npy": change_future})
    future_alpha = fixture.root / "future-alpha"
    pipeline.step3_predict_alpha(fixture.exposures, changed_future, future_alpha, window=3)
    actual = store.read_npz(future_alpha, f"alpha/{fixture.days[first]}.npz")
    for key in ("alpha", "mean_factor"):
        np.testing.assert_array_equal(actual[key], baseline[key])

    def change_mature(values):
        values[mature_at_signal] += 0.3
        return values

    changed_mature = _copy_stage(fixture.returns, fixture.root / "mature-returns",
                                 replace_arrays={"factor_returns.npy": change_mature})
    mature_alpha = fixture.root / "mature-alpha"
    pipeline.step3_predict_alpha(fixture.exposures, changed_mature, mature_alpha, window=3)
    actual = store.read_npz(mature_alpha, f"alpha/{fixture.days[first]}.npz")
    np.testing.assert_allclose(actual["mean_factor"], baseline["mean_factor"] + 0.1, atol=1e-12)


def test_complete_stages_reuse_without_numerical_work(tiny_project, monkeypatch):
    fixture = tiny_project
    _run_all(fixture)
    before = {folder: store.load_stage(folder)["fingerprint"] for folder in
              (fixture.exposures, fixture.returns, fixture.alpha, fixture.weights)}

    def unexpected(*args, **kwargs):
        raise AssertionError("A completed stage reran its numerical work")

    monkeypatch.setattr(fixture.cache, "load_factor", unexpected)
    # Instrument the numerical primitives: replacing the model helpers themselves
    # would correctly alter the stages' source-code fingerprints.
    monkeypatch.setattr(model.np.linalg, "lstsq", unexpected)
    monkeypatch.setattr(model, "linprog", unexpected)
    _run_all(fixture)
    for folder, fingerprint in before.items():
        assert store.load_stage(folder)["fingerprint"] == fingerprint


def test_mismatched_upstream_stages_are_rejected(tiny_project):
    fixture = tiny_project
    _run_all(fixture)
    other = fixture.root / "other-exposures"
    _step1(fixture, other, start="2021-01-05")
    with pytest.raises((store.StoreError, ValueError), match="(?i)(upstream|mismatch|exposure|上游|不匹配|同一批|混用)"):
        pipeline.step3_predict_alpha(other, fixture.returns, fixture.root / "wrong-alpha", window=3)
    with pytest.raises((store.StoreError, ValueError), match="(?i)(upstream|mismatch|exposure|上游|不匹配|同一批|混用)"):
        pipeline.step4_weights(other, fixture.alpha, fixture.root / "wrong-weights", max_weight=0.02)


@pytest.mark.parametrize("consumer", ["returns", "alpha", "weights"])
def test_corrupt_upstream_artifacts_are_rejected(tiny_project, consumer):
    fixture = tiny_project
    _run_all(fixture)
    source = {"returns": fixture.exposures, "alpha": fixture.returns,
              "weights": fixture.alpha}[consumer]
    manifest = store.load_stage(source)
    logical = next(name for name, item in manifest["files"].items()
                   if item["kind"] in ("npy", "npz") and name != "context.npz")
    artifact = source / manifest["files"][logical]["files"][0]["path"]
    with artifact.open("r+b") as handle:
        handle.seek(-1, 2)
        old = handle.read(1)
        handle.seek(-1, 2)
        handle.write(bytes([old[0] ^ 1]))
    with pytest.raises(store.StoreError, match="(?i)(checksum|size|mismatch)"):
        if consumer == "returns":
            pipeline.step2_factor_returns(fixture.exposures, fixture.root / "rejected-returns")
        elif consumer == "alpha":
            pipeline.step3_predict_alpha(fixture.exposures, fixture.returns,
                                         fixture.root / "rejected-alpha", window=3)
        else:
            pipeline.step4_weights(fixture.exposures, fixture.alpha,
                                    fixture.root / "rejected-weights", max_weight=0.02)


def test_same_shape_axis_change_invalidates_existing_exposures(tiny_project):
    fixture = tiny_project
    _step1(fixture)
    original = (fixture.exposures / "manifest.json").read_bytes()
    np.save(fixture.processed / "stocks.npy", fixture.stocks[::-1])
    with pytest.raises((store.StoreError, ValueError), match="(?i)(identity|mismatch|axis|不匹配|顺序)"):
        _step1(fixture, resume=True)
    assert (fixture.exposures / "manifest.json").read_bytes() == original


def test_interrupted_exposures_resume_with_committed_artifacts_and_cached_factors(tiny_project, monkeypatch):
    fixture = tiny_project
    real_lstsq = model.np.linalg.lstsq
    calls = 0

    def interrupt_second_regression(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("simulated process interruption")
        return real_lstsq(*args, **kwargs)

    # A primitive can fail without changing the model's recorded source code.
    monkeypatch.setattr(model.np.linalg, "lstsq", interrupt_second_regression)
    with pytest.raises(RuntimeError, match="simulated process interruption"):
        _step1(fixture)
    partial = json.loads((fixture.exposures / "manifest.json").read_text(encoding="utf-8"))
    assert partial["complete"] is False
    committed = {entry["path"]: (entry["sha256"], (fixture.exposures / entry["path"]).stat().st_mtime_ns)
                 for artifact in partial["files"].values() for entry in artifact["files"]}
    assert any(name.startswith("exposures/") for name in committed)
    assert fixture.loaded == fixture.factors
    with pytest.raises(store.StoreError, match="(?i)(incomplete|resume)"):
        pipeline.step2_factor_returns(fixture.exposures, fixture.returns)
    with pytest.raises(store.StoreError, match="(?i)(partial|resume)"):
        _step1(fixture)
    monkeypatch.setattr(model.np.linalg, "lstsq", real_lstsq)
    recomputed = _count_kernel_calls(model._factor_exposure, lambda: _step1(fixture, resume=True))
    context = store.read_npz(fixture.exposures, "context.npz")
    completed_dates = sum(name.startswith("exposures/") for name in partial["files"])
    assert recomputed == len(context["indices"]) - completed_dates
    assert fixture.loaded == fixture.factors  # The sampled raw-factor cache survives.
    for name, (digest, mtime) in committed.items():
        path = fixture.exposures / name
        assert store.sha256_file(path) == digest
        assert path.stat().st_mtime_ns == mtime
    assert store.load_stage(fixture.exposures)["complete"]
    pipeline.step2_factor_returns(fixture.exposures, fixture.returns)
    np.testing.assert_allclose(store.read_npy(fixture.returns, "factor_returns.npy"),
                               _legacy_oracle(fixture).returns, equal_nan=True, atol=1e-13)


def test_interrupted_returns_resume_without_refitting_committed_dates(tiny_project, monkeypatch):
    fixture = tiny_project
    _step1(fixture)
    real_lstsq = model.np.linalg.lstsq
    calls = 0

    def interrupt_second_regression(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("simulated regression interruption")
        return real_lstsq(*args, **kwargs)

    monkeypatch.setattr(model.np.linalg, "lstsq", interrupt_second_regression)
    with pytest.raises(RuntimeError, match="simulated regression interruption"):
        pipeline.step2_factor_returns(fixture.exposures, fixture.returns)
    partial = json.loads((fixture.returns / "manifest.json").read_text(encoding="utf-8"))
    assert partial["complete"] is False
    completed_dates = sum(name.startswith("regressions/") for name in partial["files"])
    assert completed_dates > 0
    committed = {entry["path"]: (entry["sha256"], (fixture.returns / entry["path"]).stat().st_mtime_ns)
                 for artifact in partial["files"].values() for entry in artifact["files"]}
    with pytest.raises(store.StoreError, match="(?i)(incomplete|resume)"):
        pipeline.step3_predict_alpha(fixture.exposures, fixture.returns, fixture.alpha, window=3)
    with pytest.raises(store.StoreError, match="(?i)(partial|resume)"):
        pipeline.step2_factor_returns(fixture.exposures, fixture.returns)
    monkeypatch.setattr(model.np.linalg, "lstsq", real_lstsq)
    refitted = _count_kernel_calls(model.fit_factor_return_details, lambda:
        pipeline.step2_factor_returns(fixture.exposures, fixture.returns, resume=True))
    context = store.read_npz(fixture.exposures, "context.npz")
    assert refitted == len(context["indices"]) - completed_dates
    for name, (digest, mtime) in committed.items():
        path = fixture.returns / name
        assert store.sha256_file(path) == digest
        assert path.stat().st_mtime_ns == mtime
    expected = _legacy_oracle(fixture)
    np.testing.assert_allclose(store.read_npy(fixture.returns, "factor_returns.npy"),
                               expected.returns, equal_nan=True, atol=1e-13)
    np.testing.assert_allclose(store.read_npy(fixture.returns, "control_returns.npy"),
                               expected.controls, equal_nan=True, atol=1e-13)
    assert len(_rows(fixture.returns / "regression_diagnostics.csv")) == len(context["indices"])
    assert store.load_stage(fixture.returns)["complete"]


def test_interrupted_weights_resume_restores_previous_portfolio(tiny_project, monkeypatch):
    fixture = tiny_project
    _step1(fixture)
    pipeline.step2_factor_returns(fixture.exposures, fixture.returns)
    pipeline.step3_predict_alpha(fixture.exposures, fixture.returns, fixture.alpha, window=3)
    expected = _legacy_oracle(fixture)
    real_linprog = model.linprog
    calls = 0

    def interrupt_second_optimization(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("simulated optimization interruption")
        return real_linprog(*args, **kwargs)

    monkeypatch.setattr(model, "linprog", interrupt_second_optimization)
    with pytest.raises(RuntimeError, match="simulated optimization interruption"):
        pipeline.step4_weights(fixture.exposures, fixture.alpha, fixture.weights, max_weight=0.02)
    partial = json.loads((fixture.weights / "manifest.json").read_text(encoding="utf-8"))
    assert partial["complete"] is False
    assert sum(name.startswith("solutions/") for name in partial["files"]) == 1
    committed = {entry["path"]: (entry["sha256"], (fixture.weights / entry["path"]).stat().st_mtime_ns)
                 for artifact in partial["files"].values() for entry in artifact["files"]}
    with pytest.raises(store.StoreError, match="(?i)(partial|resume)"):
        pipeline.step4_weights(fixture.exposures, fixture.alpha, fixture.weights, max_weight=0.02)
    monkeypatch.setattr(model, "linprog", real_linprog)
    previous_values = []
    refitted = _count_kernel_calls(model._optimize_weights, lambda:
        pipeline.step4_weights(fixture.exposures, fixture.alpha, fixture.weights,
                                max_weight=0.02, resume=True),
        on_call=lambda frame: previous_values.append(frame.f_locals["previous"].copy()))
    assert refitted == 1
    first_day, second_day = [str(fixture.days[t]) for t in expected.targets]
    sample = store.read_npz(fixture.exposures, f"exposures/{second_day}.npz")
    alpha = store.read_npz(fixture.alpha, f"alpha/{second_day}.npz")["alpha"]
    local = np.flatnonzero(sample["base"] & np.isfinite(alpha)
                           & np.isfinite(sample["styles"]).all(axis=1))
    assert np.count_nonzero(previous_values[0]) > 0
    np.testing.assert_allclose(previous_values[0], expected.weights[first_day][local], atol=1e-11)
    for name, (digest, mtime) in committed.items():
        path = fixture.weights / name
        assert store.sha256_file(path) == digest
        assert path.stat().st_mtime_ns == mtime
    for day, wanted in expected.weights.items():
        rows = _rows(fixture.weights / "weights.csv")
        actual = {row["local_symbol"]: float(row["weight"]) for row in rows if row["date"] == day}
        reference = {stock: value for stock, value in zip(fixture.stocks, wanted) if value > 1e-8}
        assert actual.keys() == reference.keys()
        np.testing.assert_allclose(list(actual.values()), [reference[stock] for stock in actual], atol=1e-11)
    assert len(_rows(fixture.weights / "schedules.csv")) == 2
    assert store.load_stage(fixture.weights)["complete"]


def test_weight_bundle_has_the_terminal_calendar_and_flag_contract(tiny_project, monkeypatch):
    fixture = tiny_project
    _run_all(fixture)
    schedules = _rows(fixture.weights / "schedules.csv")
    weights = _rows(fixture.weights / "weights.csv")
    calendar = [row["date"] for row in _rows(fixture.weights / "calendar.csv")]
    assert len(schedules) == 2
    for schedule in schedules:
        day = schedule["signal_date"]
        index = calendar.index(day)
        assert [schedule[key] for key in ("entry_date", "exit_order_date", "exit_date")] == [
            calendar[index + offset] for offset in (1, 5, 6)]
        rows = [row for row in weights if row["period_id"] == schedule["period_id"]]
        assert int(schedule["target_count"]) == len(rows)
        assert sum(float(row["weight"]) for row in rows) == pytest.approx(1)
        assert max(float(row["weight"]) for row in rows) <= 0.02 + 1e-12
    entry = _rows(fixture.weights / "entry_flags.csv")
    exit_ = _rows(fixture.weights / "exit_flags.csv")
    fields = {"date", "symbol", "is_suspended", "is_st", "limit_status",
              "is_open_limit", "listed_trading_days"}
    assert entry and exit_ and set(entry[0]) == fields and set(exit_[0]) == fields
    assert {(row["date"], row["symbol"]) for row in entry} == {
        (row["entry_date"], row["symbol"]) for row in weights}
    # Exit flags cover all ever-selected symbols on every exit-order date.
    assert {(row["date"], row["symbol"]) for row in exit_} == {
        (day, symbol) for day in {row["exit_order_date"] for row in schedules}
        for symbol in {row["symbol"] for row in weights}}
    reader_path = PROJECT / "backtests" / "style_neutral" / "main.py"
    if reader_path.is_file():
        # Import the real parser with an empty SDK; no GM initialization or API call.
        package, api = types.ModuleType("gm"), types.ModuleType("gm.api")
        package.api = api
        monkeypatch.setitem(sys.modules, "gm", package)
        monkeypatch.setitem(sys.modules, "gm.api", api)
        spec = importlib.util.spec_from_file_location("offline_style_weight_reader", reader_path)
        reader = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(reader)
        selected_days, cycles = reader.load_weight_bundle(fixture.weights)
        assert len(cycles) == 2
        assert selected_days[0] == schedules[0]["signal_date"]
        assert selected_days[-1] == schedules[-1]["exit_date"]
