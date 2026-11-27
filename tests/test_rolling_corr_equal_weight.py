"""Independent numerical and signal-contract checks for rolling correlation."""
from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path
import sys
import types

import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr

from src.strategy import rolling_factor_correlation as core

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "scripts"))


def rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def execution_reader(monkeypatch):
    """Read the actual Goldminer parser, without importing a real SDK."""
    package = types.ModuleType("gm")
    package.__path__ = []
    package.api = types.ModuleType("gm.api")
    monkeypatch.setitem(sys.modules, "gm", package)
    monkeypatch.setitem(sys.modules, "gm.api", package.api)
    spec = importlib.util.spec_from_file_location(
        "rolling_corr_execution_contract", PROJECT / "backtests/goldminer/main.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def candidate(name, mean=0.1):
    return {"factor": name, "ic_mean": mean, "ic_days": 1250,
            "direction": 1 if mean > 0 else -1}


def test_daily_spearman_reranks_on_each_joint_finite_sample():
    # Ranks formed before pairwise deletion give a different answer here.
    x = np.array([1., 1., 5., 9., 20., 25., 30., 40., np.nan, np.inf, 1e200])
    y = np.array([8., np.nan, 3., 3., 7., np.nan, 2., 4., 10., 1., -1e200])
    eligible = np.ones(len(x), dtype=bool)
    eligible[-1] = False
    valid = eligible & np.isfinite(x) & np.isfinite(y)
    expected = spearmanr(x[valid], y[valid]).statistic
    result, count = core.daily_pair_spearman(x, y, eligible, min_stocks=3)
    assert count == valid.sum()
    assert result == pytest.approx(expected, abs=2e-15)
    reverse, reverse_count = core.daily_pair_spearman(y, x, eligible, min_stocks=3)
    assert reverse_count == count
    assert reverse == pytest.approx(result, abs=2e-15)


@pytest.mark.parametrize("x,y,eligible,minimum,expected_count", [
    ([1, 2, 3], [1, 2, 3], [False, False, False], 2, 0),
    ([1, 2, 3], [1, np.nan, 3], [True]*3, 3, 2),
    ([7, 7, 7], [1, 2, 3], [True]*3, 2, 3),
    ([1, 2, 3], [7, 7, 7], [True]*3, 2, 3),
])
def test_daily_invalid_correlation_stays_missing(x, y, eligible, minimum, expected_count):
    value, count = core.daily_pair_spearman(x, y, eligible, min_stocks=minimum)
    assert count == expected_count
    assert np.isnan(value)


def test_daily_rank_is_safe_for_enormous_finite_prices():
    with np.errstate(over="raise", invalid="raise"):
        value, count = core.daily_pair_spearman(
            [-1e308, -1e200, 1e200, 1e308], [4, 3, 2, 1], [True]*4, min_stocks=2)
    assert count == 4
    assert value == pytest.approx(-1.0)


def test_daily_masks_are_pair_specific_and_do_not_use_another_factor():
    a = np.array([1., 8., 3., 5., 7., 2.])
    b = np.array([6., 5., 2., 3., 4., 1.])
    # An unrelated factor missing on all six stocks must not shrink this pair.
    unrelated = np.full(6, np.nan)
    assert not np.isfinite(unrelated).any()
    rho, n = core.daily_pair_spearman(a, b, np.ones(6, bool), min_stocks=3)
    assert n == 6
    assert rho == pytest.approx(spearmanr(a, b).statistic)


def test_ic_ranking_uses_absolute_signed_mean_and_deterministic_name_ties():
    names = ["alpha04", "alpha02", "alpha01", "alpha03", "alpha05", "alpha06"]
    ic = np.tile([0.3, -0.3, 0.3, 0.0, np.nan, 0.0], (30, 1))
    # Big alternating IC has weak signed mean; mean(abs(IC)) would rank it first.
    ic[0:16:2, 5] = 0.9
    ic[1:16:2, 5] = -0.9
    selected, exclusions = core.rank_candidates(
        ic, names, 20, lookback=20, holding_days=5, min_ic_days=10)
    assert [row["factor"] for row in selected] == ["alpha01", "alpha02", "alpha04"]
    assert [row["direction"] for row in selected] == [1, -1, 1]
    assert {row["factor"] for row in exclusions} == {"alpha03", "alpha05", "alpha06"}


def test_ic_ranking_includes_mature_boundary_and_ignores_all_future_labels():
    ic = np.zeros((28, 2))
    ic[4:8] = [[.1, -.1], [.2, -.2], [.3, -.3], [.8, -.8]]
    args = dict(lookback=8, holding_days=5, min_ic_days=4)
    selected, _ = core.rank_candidates(ic, ["alpha01", "alpha02"], 12, **args)
    assert [row["ic_days"] for row in selected] == [4, 4]
    assert selected[0]["ic_mean"] == pytest.approx(.35)
    assert selected[1]["ic_mean"] == pytest.approx(-.35)
    changed = ic.copy()
    changed[8:] = [1e20, -1e20]  # Labels not matured at T=12.
    assert core.rank_candidates(changed, ["alpha01", "alpha02"], 12, **args) == (selected, [])
    changed[7] = [-10., 10.]  # s+h == T is observable and must count.
    other, _ = core.rank_candidates(changed, ["alpha01", "alpha02"], 12, **args)
    assert next(row for row in other if row["factor"] == "alpha01")["direction"] == -1


def test_ic_lookback_is_calendar_days_not_number_of_nonmissing_observations():
    ic = np.full((40, 1), -.1)
    ic[:12] = 1000
    ic[13:15] = np.nan
    selected, _ = core.rank_candidates(
        ic, ["alpha01"], 24, lookback=12, holding_days=5, min_ic_days=6)
    assert selected[0]["ic_days"] == 6
    assert selected[0]["ic_mean"] == pytest.approx(-.1)


def test_default_1250_window_has_1246_mature_labels_at_close():
    ic = np.full((1260, 1), -.1)
    selected, _ = core.rank_candidates(ic, ["alpha01"], 1250)
    assert selected[0]["ic_days"] == 1246
    assert selected[0]["direction"] == -1


def test_ic_does_not_silently_shorten_missing_history():
    with pytest.raises(ValueError):
        core.rank_candidates(np.ones((1300, 1)), ["alpha01"], 1249)


def test_greedy_traverses_every_candidate_and_requires_each_pair_below_threshold():
    candidates = [candidate(f"alpha{i:02d}") for i in range(1, 10)]
    requested = []

    def correlation(a, b):
        requested.append((a, b))
        value = .7 if {a, b} == {"alpha03", "alpha01"} else .1
        return {"mean_abs": value, "valid_days": 1250, "total_days": 1250}

    selected, rejected, comparisons = core.select_uncorrelated(candidates, correlation)
    assert [row["factor"] for row in selected] == [
        "alpha01", "alpha02", "alpha04", "alpha05", "alpha06", "alpha07", "alpha08", "alpha09"]
    assert {row["factor"] for row in rejected} == {"alpha03"}
    assert len(selected) > 5
    assert requested
    assert comparisons
    assert any(float(row["mean_abs"]) == .7 for row in comparisons)


def test_greedy_missing_correlation_never_means_independent():
    def missing(a, b):
        return {"mean_abs": np.nan, "valid_days": 999, "total_days": 1250}
    selected, rejected, _ = core.select_uncorrelated(
        [candidate("alpha01"), candidate("alpha02")], missing)
    assert [row["factor"] for row in selected] == ["alpha01"]
    assert [row["factor"] for row in rejected] == ["alpha02"]


def cache_arrays(days=16, stocks=8):
    rng = np.random.default_rng(913)
    return {"alpha01": rng.normal(size=(days, stocks)),
            "alpha02": rng.normal(size=(days, stocks))}, np.ones((days, stocks), dtype=bool)


def test_cache_mean_is_mean_absolute_daily_rho_not_absolute_mean(tmp_path):
    a = np.tile(np.arange(8.), (10, 1))
    b = a.copy()
    b[1::2] *= -1
    data = {"alpha01": a, "alpha02": b}
    with core.DailyCorrelationCache(tmp_path, {"raw": "unit"}, data.__getitem__,
                                   np.ones(a.shape, bool), min_stocks=3) as cache:
        result = cache.mean_abs("alpha01", "alpha02", 0, 10, min_days=10)
    assert result["mean_abs"] == pytest.approx(1.0)
    assert result["valid_days"] == result["total_days"] == 10


def test_cache_counts_missing_days_and_applies_minimum_valid_days(tmp_path):
    data, eligible = cache_arrays(days=8)
    data["alpha01"][1] = np.nan
    data["alpha01"][2] = 1.0  # constant cross section
    eligible[3] = False
    with core.DailyCorrelationCache(tmp_path, {"raw": "unit"}, data.__getitem__,
                                   eligible, min_stocks=3) as cache:
        insufficient = cache.mean_abs("alpha01", "alpha02", 0, 8, min_days=6)
        enough = cache.mean_abs("alpha02", "alpha01", 0, 8, min_days=5)
    assert insufficient["valid_days"] == enough["valid_days"] == 5
    assert np.isnan(insufficient["mean_abs"])
    expected = [abs(spearmanr(data["alpha01"][day], data["alpha02"][day]).statistic)
                for day in (0, 4, 5, 6, 7)]
    assert enough["mean_abs"] == pytest.approx(np.mean(expected))


def test_cache_updates_only_new_days_never_reads_future_and_reuses_reverse_pair(tmp_path, monkeypatch):
    data, eligible = cache_arrays(days=140)
    calls = []
    real = core.daily_pair_spearman

    def counted(a, b, mask, *args, **kwargs):
        calls.append(1)
        return real(a, b, mask, *args, **kwargs)

    monkeypatch.setattr(core, "daily_pair_spearman", counted)
    with core.DailyCorrelationCache(tmp_path, {"raw": "rolling"}, data.__getitem__,
                                   eligible, min_stocks=3) as cache:
        first = cache.mean_abs("alpha01", "alpha02", 0, 70, min_days=60)
        assert len(calls) == 70
        second = cache.mean_abs("alpha01", "alpha02", 60, 130, min_days=60)
        assert len(calls) == 130
        reused = cache.mean_abs("alpha02", "alpha01", 60, 130, min_days=60)
        for key in ("mean_abs", "valid_days", "total_days"):
            assert reused[key] == second[key]
        assert reused["newly_computed_days"] == 0
        assert len(calls) == 130
        blobs = list((cache.root / "pairs").glob("*.npz"))
        assert len(blobs) == 1
        with np.load(blobs[0]) as saved:
            np.testing.assert_array_equal(saved["computed"], np.arange(140) < 130)
    with core.DailyCorrelationCache(tmp_path, {"raw": "rolling"}, data.__getitem__,
                                   eligible, min_stocks=3) as cache:
        reused = cache.mean_abs("alpha01", "alpha02", 0, 70, min_days=60)
        for key in ("mean_abs", "valid_days", "total_days"):
            assert reused[key] == first[key]
        assert reused["newly_computed_days"] == 0
        assert len(calls) == 130


def test_cache_identity_changes_with_data_and_eligibility(tmp_path):
    data, eligible = cache_arrays()
    def fingerprint(identity, mask):
        with core.DailyCorrelationCache(tmp_path, identity, data.__getitem__, mask,
                                       min_stocks=3) as cache:
            return cache.fingerprint
    first = fingerprint({"raw": "v1"}, eligible)
    second = fingerprint({"raw": "v2"}, eligible)
    changed = eligible.copy()
    changed[0, 0] = False
    third = fingerprint({"raw": "v1"}, changed)
    assert len({first, second, third}) == 3


def test_cache_corruption_is_rejected_instead_of_recomputed_silently(tmp_path):
    data, eligible = cache_arrays()
    with core.DailyCorrelationCache(tmp_path, {"raw": "unit"}, data.__getitem__,
                                   eligible, min_stocks=3) as cache:
        cache.mean_abs("alpha01", "alpha02", 0, 8, min_days=6)
        root = cache.root
    blob = next((root / "pairs").glob("*.npz"))
    contents = blob.read_bytes()
    blob.write_bytes(contents[:-9] + b"tampered!")
    with core.DailyCorrelationCache(tmp_path, {"raw": "unit"}, data.__getitem__,
                                   eligible, min_stocks=3) as cache:
        with pytest.raises((ValueError, OSError)):
            cache.mean_abs("alpha02", "alpha01", 0, 8, min_days=6)


def test_cache_prevents_two_writers_and_releases_lock_on_exit(tmp_path):
    data, eligible = cache_arrays()
    with core.DailyCorrelationCache(tmp_path, {"raw": "unit"}, data.__getitem__,
                                   eligible, min_stocks=3):
        with pytest.raises((ValueError, RuntimeError, FileExistsError, OSError)):
            core.DailyCorrelationCache(tmp_path, {"raw": "unit"}, data.__getitem__,
                                       eligible, min_stocks=3)
    with core.DailyCorrelationCache(tmp_path, {"raw": "unit"}, data.__getitem__,
                                   eligible, min_stocks=3):
        pass


def test_cache_window_is_full_and_half_open(tmp_path):
    data, eligible = cache_arrays()
    with core.DailyCorrelationCache(tmp_path, {"raw": "unit"}, data.__getitem__,
                                   eligible, min_stocks=3) as cache:
        with pytest.raises(ValueError):
            cache.mean_abs("alpha01", "alpha02", -1, 8, min_days=4)
        with pytest.raises(ValueError):
            cache.mean_abs("alpha01", "alpha02", 0, 17, min_days=4)


def import_signals():
    import step6_rolling_corr_equal_weight_signals
    return step6_rolling_corr_equal_weight_signals


def test_schedule_keeps_five_day_stock_cycles_and_t_plus_six_observation():
    signals = import_signals()
    dates = pd.bdate_range("2021-01-01", periods=78).to_numpy()
    schedules = signals.build_schedules(dates, str(dates[10])[:10], str(dates[-1])[:10])
    assert [row["index"] for row in schedules] == list(range(10, 71, 5))
    for row in schedules:
        t = row["index"]
        assert [row[key] for key in ("signal_date", "entry_date", "exit_order_date", "exit_date")] == [
            str(dates[t + shift])[:10] for shift in (0, 1, 5, 6)]
    assert signals.build_schedules(dates, str(dates[10])[:10], str(dates[-1])[:10], 2) == schedules[:2]


def test_default_cli_is_daily_correlation_1250_and_factor_rotation_60():
    args = import_signals().make_parser().parse_args([])
    assert args.lookback == 1250
    assert args.rotation_days == 60
    assert args.max_correlation == .7
    assert args.min_corr_days == args.min_ic_days == 1000
    assert args.min_stocks == 20
    assert args.top_n == 400
    assert args.candidate_n is None


@pytest.fixture
def signal_project(tmp_path, monkeypatch):
    """Five tiny periods, three factor selections, no real quote or SDK access."""
    signals = import_signals()
    processed, raw_dir = tmp_path / "processed", tmp_path / "raw"
    processed.mkdir()
    raw_dir.mkdir()
    dates = pd.bdate_range("2020-10-01", periods=100).to_numpy()
    days = dates.astype("datetime64[D]").astype(str)
    stocks = np.array([f"{j:06d}.SZ" for j in range(1, 9)])
    shape = (len(dates), len(stocks))
    np.save(processed / "dates.npy", dates)
    np.save(processed / "stocks.npy", stocks)
    quote_valid = np.ones(shape, dtype=bool)
    quote_valid[20, 7] = False
    np.savez_compressed(processed / "panel.npz", quote_close=np.full(shape, 10.),
                        quote_valid=quote_valid, ipo_eligible=np.ones(shape, bool),
                        circ_mv=np.full(shape, 1000.))
    (raw_dir / "申万一级行业分类_最新版.csv").write_text(
        "ts_code,name,industry\n000001.SZ,A,test\n", encoding="utf-8")
    names = ["alpha01", "alpha02", "alpha03", "alpha04"]
    columns = names + ["alpha30", "alpha138"]
    (processed / "daily_ic_columns.json").write_text(json.dumps(columns), encoding="utf-8")
    ic = np.tile([-.4, .3, .2, .1, np.nan, np.nan], (len(dates), 1))
    ic[20:, :2] = [-.01, .9]
    np.save(processed / "ic_h5.npy", ic)
    a = np.array([np.roll(np.arange(8.), t // 5) for t in range(len(dates))])
    c = np.array([np.roll([0., 3., 6., 1., 4., 7., 2., 5.], t // 5)
                  for t in range(len(dates))])
    values = {"alpha01": a.copy(), "alpha02": -a.copy(),
              "alpha03": c.copy(), "alpha04": c.copy()}
    values["alpha01"][20, :2] = np.nan
    values["alpha03"][20, 1] = np.nan
    flag_rows = []
    for day in days:
        for i, stock in enumerate(stocks):
            flag_rows.append({"trade_date": day, "ts_code": stock,
                              "is_suspended": 0, "is_st": int(i == 4),
                              "limit_status": 0, "is_open_limit": 0,
                              "listed_trading_days": 500})
    pd.DataFrame(flag_rows).to_parquet(raw_dir / "stock_flags.parquet", index=False)

    class FakeCache:
        metadata = {"fingerprint": "b" * 64}

        def __init__(self):
            self.shape = shape
            self.loaded = []
            self.fail_once = None

        def load_artifact(self, name):
            return processed / name

        def load_factor(self, name):
            self.loaded.append(name)
            if self.fail_once == name:
                self.fail_once = None
                raise RuntimeError("injected read interruption")
            return values[name]

    cache = FakeCache()
    monkeypatch.setattr(signals, "DATA_PROCESSED", processed)
    monkeypatch.setattr(signals, "DATA_RAW", raw_dir)
    monkeypatch.setattr(signals, "OUTPUT", tmp_path / "output")
    monkeypatch.setattr(signals, "EXPECTED_FACTOR_COUNT", len(names))
    monkeypatch.setattr(signals, "_load_cache", lambda path: cache)
    monkeypatch.setattr(signals, "_validate_axes", lambda *args: None)
    monkeypatch.setattr(signals, "_industry_mapping", lambda axis: (
        np.array([0, 0, 0, 0, 0, 0, -1, 0]), ["test"]))

    def styles(panel, eligible):
        result = np.ones((3, *shape))
        result[:, :, 5] = np.nan
        return result

    monkeypatch.setattr(signals, "_style_panel", styles)
    output = tmp_path / "signals"
    args = ["--start", str(days[20]), "--end", str(days[-1]), "--lookback", "20",
            "--rotation-days", "10", "--min-corr-days", "12", "--min-ic-days", "12",
            "--min-stocks", "5", "--top-n", "3", "--max-periods", "5",
            "--work-dir", str(tmp_path / "work"), "--corr-cache-dir", str(tmp_path / "corr"),
            "--output-dir", str(output)]
    return types.SimpleNamespace(signals=signals, root=tmp_path, processed=processed,
                                 raw_dir=raw_dir, dates=dates, days=days, stocks=stocks,
                                 values=values, cache=cache, output=output, args=args)


def test_generated_bundle_is_executable_and_has_independent_rotation_and_stock_dates(signal_project, monkeypatch):
    fixture = signal_project
    fixture.signals.main(fixture.args)
    manifest = json.loads((fixture.output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["complete"] is True
    assert manifest["correlation_sample_step"] == 1
    assert manifest["period_count"] == 5
    assert manifest["candidate_n"] == manifest["top_n"] == 3
    assert manifest["sample_uses_future_returns"] is False
    rotations = rows(fixture.output / "factor_rotations.csv")
    assert [row["rotation_date"] for row in rotations] == list(fixture.days[[20, 30, 40]])
    assert all(int(row["lookback_days"]) == 20 for row in rotations)
    assert all(int(row["selected_count"]) == 2 for row in rotations)
    assert [row["last_mature_ic_signal_date"] for row in rotations] == list(fixture.days[[15, 25, 35]])
    assert [row["last_mature_ic_label_end_date"] for row in rotations] == list(fixture.days[[20, 30, 40]])
    selection = rows(fixture.output / "factor_selection.csv")
    selected = {day: [row["factor"] for row in selection if row["rotation_date"] == day]
                for day in (fixture.days[20], fixture.days[30], fixture.days[40])}
    assert selected[fixture.days[20]] == ["alpha01", "alpha03"]
    assert selected[fixture.days[30]] == selected[fixture.days[40]] == ["alpha02", "alpha03"]
    sample_rows = rows(fixture.output / "sample_diagnostics.csv")
    assert [row["rotation_date"] for row in sample_rows] == list(fixture.days[[20, 20, 30, 30, 40]])
    reader = execution_reader(monkeypatch)
    calendar, cycles = reader.load_signal_cycles(fixture.output)
    assert len(cycles) == 5
    assert calendar[0] == fixture.days[20]
    assert calendar[-1] == fixture.days[46]
    assert all(cycle["target_count"] == 3 for cycle in cycles)
    assert [cycle["signal"] for cycle in cycles] == list(fixture.days[[20, 25, 30, 35, 40]])
    # Every factor is decompressed once despite repeated correlations and rotations.
    assert sorted(fixture.cache.loaded) == ["alpha01", "alpha02", "alpha03", "alpha04"]


def test_signal_uses_current_factor_count_fixed_divisor_and_50_percent_coverage(signal_project):
    fixture = signal_project
    fixture.signals.main(fixture.args)
    first = [row for row in rows(fixture.output / "targets.csv") if row["period_id"] == "1"]
    assert {row["local_symbol"] for row in first} == set(fixture.stocks[[0, 2, 3]])
    # Manual factor standardization on the admitted sample, not all stock rows.
    sample = np.array([0, 2, 3])
    a = fixture.values["alpha01"][20, sample]
    c = fixture.values["alpha03"][20, sample]
    a_z = np.zeros(3)
    finite = np.isfinite(a)
    a_z[finite] = (a[finite] - a[finite].mean()) / a[finite].std()
    c_z = (c - c.mean()) / c.std()
    expected = (-a_z + c_z) / 2
    expected_by_name = dict(zip(fixture.stocks[sample], expected))
    for row in first:
        assert float(row["factor_value"]) == pytest.approx(expected_by_name[row["local_symbol"]])
        assert float(row["weight"]) == pytest.approx(1/3)
    half_covered = next(row for row in first if row["local_symbol"] == fixture.stocks[0])
    assert float(half_covered["coverage"]) == .5
    diagnostics = rows(fixture.output / "sample_diagnostics.csv")[0]
    assert int(diagnostics["base_stocks"]) == 4
    assert int(diagnostics["sample_stocks"]) == 3


def test_real_60_day_rotation_freezes_first_twelve_five_day_periods(signal_project):
    fixture = signal_project
    # Override the small fixture's 10-day rotation; use production's 60 sessions.
    fixture.signals.main(fixture.args + ["--rotation-days", "60", "--max-periods", "14"])
    rotations = rows(fixture.output / "factor_rotations.csv")
    assert [row["rotation_date"] for row in rotations] == list(fixture.days[[20, 80]])
    samples = rows(fixture.output / "sample_diagnostics.csv")
    assert len(samples) == 14
    assert [row["rotation_date"] for row in samples] == [fixture.days[20]] * 12 + [fixture.days[80]] * 2
    assert [row["signal_date"] for row in samples] == list(fixture.days[np.arange(20, 86, 5)])
    selection = rows(fixture.output / "factor_selection.csv")
    assert [row["factor"] for row in selection if row["rotation_date"] == fixture.days[20]] == [
        "alpha01", "alpha03"]
    assert [row["factor"] for row in selection if row["rotation_date"] == fixture.days[80]] == [
        "alpha02", "alpha03"]
    # Stocks are still rescored every five sessions while factor membership is frozen.
    targets = rows(fixture.output / "targets.csv")
    first_twelve_orders = {tuple(row["symbol"] for row in targets if row["period_id"] == str(p))
                           for p in range(1, 13)}
    assert len(first_twelve_orders) > 1


def test_complete_output_requires_resume_and_is_verified_without_recalculation(signal_project, monkeypatch):
    fixture = signal_project
    fixture.signals.main(fixture.args)
    before = (fixture.output / "targets.csv").read_bytes()
    with pytest.raises(FileExistsError):
        fixture.signals.main(fixture.args)
    def must_not_generate(*args, **kwargs):
        raise AssertionError("a completed signal bundle must not rerun generation")
    monkeypatch.setattr(fixture.signals, "_generate", must_not_generate)
    fixture.signals.main(fixture.args + ["--resume"])
    assert (fixture.output / "targets.csv").read_bytes() == before
    # Valid manifest does not exempt its CSV files from the integrity check.
    with (fixture.output / "targets.csv").open("ab") as stream:
        stream.write(b"tampered")
    with pytest.raises(ValueError, match="损坏"):
        fixture.signals.main(fixture.args + ["--resume"])


def test_resume_rejects_changed_parameters_and_retains_completed_result(signal_project):
    fixture = signal_project
    fixture.signals.main(fixture.args)
    before = (fixture.output / "manifest.json").read_bytes()
    with pytest.raises(ValueError):
        fixture.signals.main(fixture.args + ["--max-correlation", "0.6", "--resume"])
    assert (fixture.output / "manifest.json").read_bytes() == before


def test_interrupted_generation_is_not_published_and_can_resume(signal_project):
    fixture = signal_project
    fixture.cache.fail_once = "alpha01"
    with pytest.raises(RuntimeError, match="injected"):
        fixture.signals.main(fixture.args)
    pending = fixture.output.with_name("." + fixture.output.name + ".pending")
    assert not fixture.output.exists()
    assert pending.is_dir()
    assert not (pending / "manifest.json").exists()
    with pytest.raises(ValueError, match="未完成"):
        fixture.signals.main(fixture.args)
    fixture.signals.main(fixture.args + ["--resume"])
    assert fixture.output.is_dir()
    assert not pending.exists()
    assert json.loads((fixture.output / "manifest.json").read_text())["complete"] is True


def test_insufficient_full_history_and_non_mainland_stock_axis_fail_before_work(signal_project):
    fixture = signal_project
    with pytest.raises(ValueError, match="完整历史"):
        fixture.signals.main(fixture.args + ["--lookback", "21"])
    assert fixture.cache.loaded == []
    assert not fixture.output.exists()
    changed = fixture.stocks.copy()
    changed[0] = "000001.BJ"
    np.save(fixture.processed / "stocks.npy", changed)
    with pytest.raises(ValueError, match="非沪深"):
        fixture.signals.main(fixture.args)
    assert fixture.cache.loaded == []
