"""Independent pairwise oracle checks for the pandas daily matrix backend.

All data is synthetic and kept in pytest temporary directories.  Importing the
real Goldminer parser is isolated with a stub SDK; no external service is used.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

from src.strategy import rolling_factor_correlation as oracle
from src.strategy import pandas_factor_correlation as batch

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "scripts"))
from test_rolling_corr_equal_weight import signal_project, rows, execution_reader


def oracle_matrix(values, eligible, minimum):
    factors = values.shape[1]
    rho = np.full((factors, factors), np.nan)
    counts = np.zeros((factors, factors), dtype=np.int32)
    for i in range(factors):
        for j in range(i, factors):
            value, n = oracle.daily_pair_spearman(
                values[:, i], values[:, j], eligible, min_stocks=minimum)
            rho[i, j] = rho[j, i] = value
            counts[i, j] = counts[j, i] = n
    return rho, counts


def panels(days=36, stocks=9, factors=4):
    rng = np.random.default_rng(13059)
    names = [f"alpha{i+1:02d}" for i in range(factors)]
    data = {name: rng.normal(size=(days, stocks)) for name in names}
    eligible = np.ones((days, stocks), dtype=bool)
    return names, data, eligible


def make_cache(folder, names, data, eligible, **kwargs):
    kwargs.setdefault("min_stocks", 3)
    return batch.PandasDailyCorrelationCache(
        folder, {"raw": "synthetic-v1"}, data.__getitem__, eligible,
        factor_names=names, **kwargs)


def assert_window_matches_oracle(cache, names, data, eligible, start, end, minimum_days):
    for i, a in enumerate(names):
        for b in names[i+1:]:
            daily = [oracle.daily_pair_spearman(data[a][d], data[b][d], eligible[d],
                                               min_stocks=3)[0]
                     for d in range(start, end)]
            daily = np.asarray(daily)
            valid = np.isfinite(daily)
            report = cache.mean_abs(a, b, start, end, min_days=minimum_days)
            assert report["valid_days"] == valid.sum()
            assert report["total_days"] == end - start
            if valid.sum() < minimum_days:
                assert np.isnan(report["mean_abs"])
            else:
                assert report["mean_abs"] == pytest.approx(
                    np.abs(daily[valid]).mean(), abs=5e-14)


def test_pandas_matrix_matches_each_pairs_own_sample_and_average_ties():
    rng = np.random.default_rng(1250)
    values = rng.integers(-4, 6, size=(63, 11)).astype(float)
    values[rng.random(values.shape) < .18] = np.nan
    values[::9, 2] = np.inf
    values[::7, 3] = -np.inf
    values[:, 8] = 2.
    values[:, 9] = np.nan
    values[6:, 10] = np.nan
    eligible = rng.random(63) > .12
    before = values.copy()
    actual, counts = batch.daily_spearman_matrix(values, eligible, min_stocks=20)
    expected, expected_counts = oracle_matrix(values, eligible, 20)
    np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-13, equal_nan=True)
    np.testing.assert_array_equal(counts, expected_counts)
    assert actual.dtype == np.float64
    assert counts.dtype == np.int32
    np.testing.assert_array_equal(values, before)


def test_shared_negative_infinities_are_removed_before_pandas_ranking():
    # pandas 1.5.3's uncleaned Spearman fastpath can preserve the rank shift
    # created by common -inf rows, unlike exact pairwise finite deletion.
    values = np.array([[-np.inf, -np.inf, np.inf],
                       [1., 3., 4.], [2., 1., 2.], [3., 4., 1.],
                       [4., 2., 3.], [5., 6., 5.], [6., 5., 6.]])
    actual, counts = batch.daily_spearman_matrix(values, np.ones(7, bool), min_stocks=3)
    expected, expected_counts = oracle_matrix(values, np.ones(7, bool), 3)
    np.testing.assert_allclose(actual, expected, atol=1e-14, rtol=1e-14)
    np.testing.assert_array_equal(counts, expected_counts)
    assert counts[0, 1] == 6


def test_original_factor_sign_and_negative_daily_correlation_are_preserved():
    x = np.array([-8., -3., -1., 0., 1., 3., 8.])
    values = np.column_stack([x, -x, np.abs(x)])
    rho, counts = batch.daily_spearman_matrix(values, np.ones(7, bool), min_stocks=3)
    assert rho[0, 1] == pytest.approx(-1.)
    assert rho[0, 2] == pytest.approx(0.)
    assert counts[0, 1] == 7


@pytest.mark.parametrize("minimum,mask", [
    (3, np.zeros(8, bool)),
    (9, np.ones(8, bool)),
    (3, np.array([True, False, True, False, True, False, True, False])),
])
def test_empty_or_small_daily_samples_stay_missing(minimum, mask):
    values = np.column_stack([np.arange(8.), np.ones(8), np.arange(8.)[::-1]])
    rho, counts = batch.daily_spearman_matrix(values, mask, min_stocks=minimum)
    expected, expected_counts = oracle_matrix(values, mask, minimum)
    np.testing.assert_allclose(rho, expected, equal_nan=True, atol=1e-14)
    np.testing.assert_array_equal(counts, expected_counts)


@pytest.mark.parametrize("values,mask,minimum", [
    (np.ones(4), np.ones(4, bool), 2),
    (np.ones((4, 2)), np.ones(3, bool), 2),
    (np.ones((4, 2)), np.ones(4, int), 2),
    (np.ones((4, 2)), np.ones(4, bool), 1),
])
def test_invalid_daily_matrix_inputs_fail_clearly(values, mask, minimum):
    with pytest.raises(ValueError):
        batch.daily_spearman_matrix(values, mask, min_stocks=minimum)


def test_same_day_is_batched_once_for_all_pairs_and_reverse_queries(tmp_path, monkeypatch):
    names, data, eligible = panels(days=20)
    calls = []
    real = batch.daily_spearman_matrix

    def counted(values, mask, *args, **kwargs):
        calls.append(values.shape)
        return real(values, mask, *args, **kwargs)

    monkeypatch.setattr(batch, "daily_spearman_matrix", counted)
    with make_cache(tmp_path, names, data, eligible, batch_days=4) as cache:
        result = cache.prepare_window(2, 16, min_days=10)
        assert result["computed_days"] == 14
        assert result["reused_days"] == 0
        assert result["total_days"] == 14
        assert calls == [(9, 4)] * 14
        for a in names:
            for b in names:
                if a != b:
                    cache.mean_abs(a, b, 2, 16, min_days=10)
        assert len(calls) == 14
        reused = cache.prepare_window(2, 16, min_days=10)
        assert reused["computed_days"] == 0
        assert reused["reused_days"] == 14
        assert len(calls) == 14


def test_signed_daily_cache_is_abs_before_time_average(tmp_path):
    a = np.tile(np.arange(8.), (12, 1))
    b = a.copy()
    b[1::2] *= -1.
    names, data = ["alpha01", "alpha02"], {"alpha01": a, "alpha02": b}
    with make_cache(tmp_path, names, data, np.ones(a.shape, bool)) as cache:
        report = cache.mean_abs("alpha01", "alpha02", 0, 12, min_days=12)
        assert report["mean_abs"] == pytest.approx(1.)
        assert report["valid_days"] == 12
        root = cache.root
    # The matrix backend still stores signed daily rho for auditability.
    blobs = list((root / "days").glob("*.npz"))
    signs = []
    for path in blobs:
        with np.load(path) as saved:
            signs.extend(saved["rho"].tolist())
    assert any(value > .99 for value in signs)
    assert any(value < -.99 for value in signs)


def test_effective_day_threshold_counts_nan_and_constant_daily_matrices(tmp_path):
    names, data, eligible = panels(days=9, factors=3)
    data[names[0]][1] = np.nan
    data[names[0]][2] = 2.
    eligible[3] = False
    with make_cache(tmp_path, names, data, eligible) as cache:
        cache.prepare_window(0, 9, min_days=7)
        report = cache.mean_abs(names[0], names[1], 0, 9, min_days=7)
        assert report["valid_days"] == 6
        assert np.isnan(report["mean_abs"])
        assert_window_matches_oracle(cache, names, data, eligible, 0, 9, 6)


@pytest.mark.parametrize("lookback", [20, 250, 1250])
def test_exact_point_seven_is_rejected_after_daily_window_accumulation(tmp_path, lookback):
    # This permutation has exact Spearman correlation 0.7.  A naive sequential
    # float64 sum used to return 0.6999999999999997 over 20 identical days and
    # incorrectly admit the second factor despite the strict <0.7 rule.
    names = ["alpha01", "alpha02"]
    x = np.tile(np.array([0., 1., 2., 3., 4.]), (lookback, 1))
    y = np.tile(np.array([0., 1., 3., 4., 2.]), (lookback, 1))
    data = dict(zip(names, [x, y]))
    eligible = np.ones(x.shape, bool)
    daily, _ = batch.daily_spearman_matrix(np.column_stack([x[0], y[0]]), eligible[0],
                                          min_stocks=3)
    assert daily[0, 1] == .7
    with make_cache(tmp_path, names, data, eligible, batch_days=64) as cache:
        report = cache.mean_abs(*names, 0, lookback, min_days=lookback)
        assert report["valid_days"] == lookback
        assert report["mean_abs"] >= .7
        selected, rejected, _ = oracle.select_uncorrelated(
            [{"factor": names[0]}, {"factor": names[1]}],
            lambda a, b: cache.mean_abs(a, b, 0, lookback, min_days=lookback),
            threshold=.7)
        assert [row["factor"] for row in selected] == [names[0]]
        assert [row["factor"] for row in rejected] == [names[1]]
        assert rejected[0]["reason"] == "correlation_at_or_above_threshold"


def test_exact_threshold_survives_multiple_incremental_60_day_shifts(tmp_path):
    names = ["alpha01", "alpha02"]
    length, lookback = 1430, 1250
    x = np.tile(np.array([0., 1., 2., 3., 4.]), (length, 1))
    y = np.tile(np.array([0., 1., 3., 4., 2.]), (length, 1))
    data = dict(zip(names, [x, y]))
    with make_cache(tmp_path, names, data, np.ones(x.shape, bool), batch_days=64) as cache:
        for start in (0, 60, 120, 180):
            end = start + lookback
            prepared = cache.prepare_window(start, end, min_days=1000)
            assert prepared["computed_days"] == (lookback if start == 0 else 60)
            report = cache.mean_abs(*names, start, end, min_days=1000)
            assert report["valid_days"] == lookback
            assert report["mean_abs"] >= .7
            selected, rejected, _ = oracle.select_uncorrelated(
                [{"factor": names[0]}, {"factor": names[1]}],
                lambda a, b: cache.mean_abs(a, b, start, end, min_days=1000),
                threshold=.7)
            assert [row["factor"] for row in selected] == [names[0]]
            assert len(rejected) == 1


def test_full_1250_day_window_enforces_1000_effective_days(tmp_path):
    a = np.tile(np.arange(4.), (1250, 1))
    b = -a.copy()
    a[:250] = np.nan
    names = ["alpha01", "alpha02"]
    data = dict(zip(names, [a, b]))
    with make_cache(tmp_path, names, data, np.ones(a.shape, bool), batch_days=64) as cache:
        cache.prepare_window(0, 1250, min_days=1000)
        report = cache.mean_abs(*names, 0, 1250, min_days=1000)
        assert report["valid_days"] == 1000
        assert report["mean_abs"] == pytest.approx(1.)
        assert np.isnan(cache.mean_abs(*names, 0, 1250, min_days=1001)["mean_abs"])


def test_rolling_60_day_shift_computes_only_60_new_daily_matrices(tmp_path, monkeypatch):
    names, data, eligible = panels(days=140, factors=3)
    calls = []
    real = batch.daily_spearman_matrix

    def counted(values, mask, *args, **kwargs):
        calls.append(1)
        return real(values, mask, *args, **kwargs)

    monkeypatch.setattr(batch, "daily_spearman_matrix", counted)
    with make_cache(tmp_path, names, data, eligible, batch_days=7) as cache:
        cache.prepare_window(0, 70, min_days=60)
        assert len(calls) == 70
        shifted = cache.prepare_window(60, 130, min_days=60)
        assert shifted["computed_days"] == 60
        assert shifted["reused_days"] == 10
        assert len(calls) == 130
        assert_window_matches_oracle(cache, names, data, eligible, 60, 130, 60)
        assert len(calls) == 130
        # No cache record or raw row is requested for the future 130..139.
        records = [int(path.stem) for path in (cache.root / "days").glob("*.json")]
        assert sorted(records) == list(range(130))


def test_block_loader_avoids_per_date_panel_opens_and_does_not_read_future(tmp_path):
    names, data, eligible = panels(days=50, factors=3)
    blocks = []

    def cannot_load_panel(name):
        raise AssertionError("a supplied block loader must be used")

    def read_block(requested, start, end):
        assert list(requested) == names
        assert 5 <= start < end <= 29
        assert end - start <= 6
        blocks.append((start, end))
        return np.stack([data[name][start:end] for name in requested], axis=2)

    with batch.PandasDailyCorrelationCache(
        tmp_path, {"raw": "block-test"}, cannot_load_panel, eligible, factor_names=names,
        min_stocks=3, batch_days=6, row_block_loader=read_block,
    ) as cache:
        cache.prepare_window(5, 29, min_days=20)
        assert blocks == [(5, 11), (11, 17), (17, 23), (23, 29)]
        assert_window_matches_oracle(cache, names, data, eligible, 5, 29, 20)
        assert len(blocks) == 4


def test_window_aggregates_remain_correct_for_forward_backwards_and_disjoint_requests(tmp_path):
    names, data, eligible = panels(days=80, factors=4)
    data[names[0]][13:18] = np.nan
    data[names[1]][26:29] = 3.
    eligible[::17] = False
    with make_cache(tmp_path, names, data, eligible, batch_days=8) as cache:
        for start, end in ((0, 20), (10, 30), (15, 35), (2, 22), (55, 78)):
            cache.prepare_window(start, end, min_days=12)
            assert_window_matches_oracle(cache, names, data, eligible, start, end, 12)


def test_reopening_and_changing_batch_size_reuses_identical_daily_cache(tmp_path):
    names, data, eligible = panels()
    with make_cache(tmp_path, names, data, eligible, batch_days=7) as cache:
        cache.prepare_window(3, 25, min_days=20)
        fingerprint = cache.fingerprint
        expected = cache.mean_abs(names[0], names[2], 3, 25, min_days=20)
    with make_cache(tmp_path, names, data, eligible, batch_days=2) as cache:
        assert cache.fingerprint == fingerprint
        report = cache.prepare_window(3, 25, min_days=20)
        assert report["computed_days"] == 0
        assert report["reused_days"] == 22
        actual = cache.mean_abs(names[2], names[0], 3, 25, min_days=20)
        for key in ("mean_abs", "valid_days", "total_days"):
            assert actual[key] == pytest.approx(expected[key], abs=2e-14)


def test_backend_and_factor_axis_and_eligibility_are_cache_identity(tmp_path):
    names, data, eligible = panels()
    with oracle.DailyCorrelationCache(tmp_path, {"raw": "synthetic-v1"}, data.__getitem__,
                                      eligible, min_stocks=3) as old:
        old_root = old.root
    with make_cache(tmp_path, names, data, eligible) as cache:
        first = cache.fingerprint
        assert cache.root != old_root
        saved = (cache.root / "manifest.json").read_text(encoding="utf-8")
        assert pd.__version__ in saved
        assert "pandas" in saved.lower()
    with make_cache(tmp_path, names[::-1], data, eligible) as cache:
        assert cache.fingerprint != first
    changed = eligible.copy()
    changed[0, 0] = False
    with make_cache(tmp_path, names, data, changed) as cache:
        assert cache.fingerprint != first


def test_corrupt_daily_cache_fails_instead_of_silently_recalculating(tmp_path):
    names, data, eligible = panels()
    with make_cache(tmp_path, names, data, eligible) as cache:
        cache.prepare_window(0, 9, min_days=7)
        root = cache.root
    blob = next((root / "days").glob("*.npz"))
    contents = blob.read_bytes()
    blob.write_bytes(contents[:-8] + b"tampered")
    with make_cache(tmp_path, names, data, eligible) as cache:
        with pytest.raises((ValueError, OSError)):
            cache.prepare_window(0, 9, min_days=7)


def test_cache_single_writer_and_close_release_lock(tmp_path):
    names, data, eligible = panels()
    with make_cache(tmp_path, names, data, eligible) as cache:
        with pytest.raises((RuntimeError, OSError, ValueError)):
            make_cache(tmp_path, names, data, eligible)
    with pytest.raises(RuntimeError):
        cache.prepare_window(0, 5, min_days=3)
    with make_cache(tmp_path, names, data, eligible) as reopened:
        reopened.prepare_window(0, 5, min_days=3)


@pytest.mark.parametrize("start,end", [(-1, 8), (0, 37), (7, 7), (8, 5)])
def test_window_bounds_never_shorten_or_read_future(tmp_path, start, end):
    names, data, eligible = panels()
    with make_cache(tmp_path, names, data, eligible) as cache:
        with pytest.raises(ValueError):
            cache.prepare_window(start, end, min_days=3)


def test_interrupted_batch_keeps_committed_days_and_resumes(tmp_path, monkeypatch):
    names, data, eligible = panels(days=15, factors=3)
    real = batch.daily_spearman_matrix
    completed = []

    def fail_once(values, mask, *args, **kwargs):
        if len(completed) == 3:
            raise RuntimeError("synthetic batch interruption")
        completed.append(1)
        return real(values, mask, *args, **kwargs)

    monkeypatch.setattr(batch, "daily_spearman_matrix", fail_once)
    with make_cache(tmp_path, names, data, eligible, batch_days=4) as cache:
        with pytest.raises(RuntimeError, match="synthetic batch"):
            cache.prepare_window(0, 12, min_days=8)
    monkeypatch.setattr(batch, "daily_spearman_matrix", real)
    with make_cache(tmp_path, names, data, eligible, batch_days=2) as cache:
        report = cache.prepare_window(0, 12, min_days=8)
        assert report["reused_days"] == 3
        assert report["computed_days"] == 9
        assert_window_matches_oracle(cache, names, data, eligible, 0, 12, 8)


def test_cli_default_identifies_pandas_backend_without_changing_research_parameters(signal_project):
    fixture = signal_project
    args = fixture.signals.make_parser().parse_args([])
    fixture.signals._validate(args)
    assert args.corr_batch_days == 16
    assert args.lookback == 1250
    assert args.rotation_days == 60
    assert args.max_correlation == .7
    assert args.output_dir.name.endswith("_pandas")


def test_generated_pandas_bundle_matches_pairwise_oracle_factor_selection(signal_project, monkeypatch):
    fixture = signal_project
    fixture.signals.main(fixture.args)
    manifest = json.loads((fixture.output / "manifest.json").read_text(encoding="utf-8"))
    assert "pandas" in manifest["correlation_backend"].lower()
    assert manifest["correlation_sample_step"] == 1
    selected = rows(fixture.output / "factor_selection.csv")
    checks = rows(fixture.output / "correlation_checks.csv")
    names = sorted(fixture.values)
    ic = np.load(fixture.processed / "ic_h5.npy")[:, :len(names)]
    with np.load(fixture.processed / "panel.npz") as z:
        eligible = z["quote_valid"] & z["ipo_eligible"]
    for t in (20, 30, 40):
        candidates, _ = oracle.rank_candidates(ic, names, t, lookback=20,
                                               holding_days=5, min_ic_days=12)

        def pair(a, b):
            daily = np.array([oracle.daily_pair_spearman(
                fixture.values[a][d], fixture.values[b][d], eligible[d], min_stocks=5)[0]
                              for d in range(t-20, t)])
            valid = np.isfinite(daily)
            return {"mean_abs": np.abs(daily[valid]).mean() if valid.sum() >= 12 else np.nan,
                    "valid_days": int(valid.sum()), "total_days": 20}

        expected, rejected, compared = oracle.select_uncorrelated(candidates, pair, threshold=.7)
        actual = [row for row in selected if row["rotation_date"] == fixture.days[t]]
        assert [row["factor"] for row in actual] == [row["factor"] for row in expected]
        assert [int(row["direction"]) for row in actual] == [row["direction"] for row in expected]
        actual_checks = [row for row in checks if row["rotation_date"] == fixture.days[t]]
        assert len(actual_checks) == len(compared)
        for got, wanted in zip(actual_checks, compared):
            assert got["factor"] == wanted["factor"]
            assert got["selected_factor"] == wanted["selected_factor"]
            assert float(got["mean_abs"]) == pytest.approx(wanted["mean_abs"], abs=3e-14)
            assert int(got["valid_days"]) == wanted["valid_days"]
    reader = execution_reader(monkeypatch)
    calendar, cycles = reader.load_signal_cycles(fixture.output)
    assert len(cycles) == 5
    assert calendar[0] == fixture.days[20]
    before = (fixture.output / "targets.csv").read_bytes()
    # Batch size changes memory use, not data identity or signal semantics.
    fixture.signals.main(fixture.args + ["--corr-batch-days", "2", "--resume"])
    assert (fixture.output / "targets.csv").read_bytes() == before
