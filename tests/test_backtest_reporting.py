"""Independent, hand-calculated curve and benchmark checks; synthetic data only."""
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.backtest_reporting import export_backtest_curves


@pytest.fixture
def example():
    dates = np.asarray(pd.bdate_range("2024-01-02", periods=16).strftime("%Y-%m-%d"),
                       dtype=object)
    opens = np.full(16, 77., dtype=float)
    closes = np.full(16, 88., dtype=float)
    # Three fixed five-trading-day windows: O[1]->C[5], O[6]->C[10], O[11]->C[15].
    # Overnight gaps distinguish a continuous index from the matched-window index.
    opens[[1, 6, 11]] = [100., 121., 144.]
    closes[[5, 10, 15]] = [110., 132., 108.]
    returns = np.array([[-.1, 0., .1, .2, .3],
                        [.2, .1, 0., -.1, -.2],
                        [.05, -.05, .1, -.1, 0.]])
    sizes = [[1001, 1000, 1000, 1000, 1000],
             [1002, 1002, 1002, 1001, 1001],
             [999, 999, 999, 999, 998]]
    cash = [[1, 0, 2, 0, 3], [0, 1, 0, 0, 0], [4, 0, 0, 1, 0]]
    stale = [[0, 4, 0, 1, 0], [2, 0, 3, 0, 0], [0, 0, 1, 0, 2]]
    result = {
        "group_period_returns": returns.tolist(),
        "group_cumret": np.cumprod(1 + returns, axis=0).T.tolist(),
        "missing_diagnostics": {
            "n_groups": 5,
            "rebalance_indices": [0, 5, 10],
            "rebalance_dates": dates[[0, 5, 10]].tolist(),
            "valid_signal_count": list(map(sum, sizes)),
            "group_sizes": sizes,
            "group_cash_entries": cash,
            "group_stale_settlements": stale,
        },
    }
    return {"results": {"alpha42": result}, "dates": dates,
            "benchmark_open": opens, "benchmark_close": closes, "returns": returns}


def export(example, output_dir, **changes):
    arguments = {name: example[name] for name in (
        "results", "dates", "benchmark_open", "benchmark_close")}
    arguments.update(output_dir=output_dir, horizon=5, make_plots=False)
    arguments.update(changes)
    return export_backtest_curves(**arguments)


def frame(metadata, file_key):
    return pd.read_csv(metadata["files"][file_key])


def test_every_factor_group_period_is_recorded_with_returns_and_events(example, tmp_path):
    metadata = export(example, tmp_path)
    wide = frame(metadata, "period_returns")
    long = frame(metadata, "group_period_returns")
    assert len(wide) == 3
    assert len(long) == 3 * 5
    assert not long.duplicated(["factor", "group", "period"]).any()
    assert set(long["group"]) == {"Q1", "Q2", "Q3", "Q4", "Q5"}
    expected_nav = np.array([[.9, 1., 1.1, 1.2, 1.3],
                             [1.08, 1.1, 1.1, 1.08, 1.04],
                             [1.134, 1.045, 1.21, .972, 1.04]])
    diagnostic = example["results"]["alpha42"]["missing_diagnostics"]
    for period in range(3):
        for group in range(5):
            row = long[(long["period"] == period + 1)
                       & (long["group"] == f"Q{group + 1}")].iloc[0]
            assert row["factor"] == "alpha42"
            assert row["return"] == pytest.approx(example["returns"][period, group])
            assert row["nav"] == pytest.approx(expected_nav[period, group])
            assert row["size"] == diagnostic["group_sizes"][period][group]
            assert row["cash_slots"] == diagnostic["group_cash_entries"][period][group]
            assert row["stale_slots"] == diagnostic["group_stale_settlements"][period][group]
            assert wide.loc[period, f"Q{group + 1}_return"] == pytest.approx(row["return"])
            assert wide.loc[period, f"Q{group + 1}_nav"] == pytest.approx(row["nav"])
    assert metadata["factors"]["alpha42"]["return_source"] == "group_period_returns"


def test_dates_use_actual_entry_and_exit_not_next_signal(example, tmp_path):
    metadata = export(example, tmp_path)
    wide = frame(metadata, "period_returns")
    long = frame(metadata, "group_period_returns")
    for i, signal in enumerate([0, 5, 10]):
        assert wide.loc[i, "period"] == i + 1
        assert wide.loc[i, "signal_date"] == example["dates"][signal]
        assert wide.loc[i, "entry_date"] == example["dates"][signal + 1]
        assert wide.loc[i, "exit_date"] == example["dates"][signal + 5]
        rows = long[long["period"] == i + 1]
        assert rows["signal_date"].eq(example["dates"][signal]).all()
        assert rows["entry_date"].eq(example["dates"][signal + 1]).all()
        assert rows["exit_date"].eq(example["dates"][signal + 5]).all()
    # Final exit must be retained although there is no subsequent signal.
    assert wide.loc[2, "exit_date"] == example["dates"][-1]


def test_continuous_and_matched_benchmark_have_different_hand_calculated_paths(example, tmp_path):
    wide = frame(export(example, tmp_path), "period_returns")
    np.testing.assert_allclose(wide["csi500_nav"], [1.1, 1.32, 1.08])
    np.testing.assert_allclose(wide["csi500_return"], [.1, .2, 108 / 132 - 1])
    np.testing.assert_allclose(wide["csi500_matched_return"], [.1, 132 / 121 - 1, -.25])
    np.testing.assert_allclose(wide["csi500_matched_nav"], [1.1, 1.2, .9])
    assert wide.loc[2, "csi500_nav"] != pytest.approx(wide.loc[2, "csi500_matched_nav"])


def test_all_stock_equal_weight_reference_weights_by_actual_group_size(example, tmp_path):
    wide = frame(export(example, tmp_path), "period_returns")
    # Group means must be weighted by membership, not blindly averaged across Q1-Q5.
    sizes = np.asarray(example["results"]["alpha42"]["missing_diagnostics"]["group_sizes"])
    expected_return = (example["returns"] * sizes).sum(axis=1) / sizes.sum(axis=1)
    np.testing.assert_allclose(wide["equal_weight_universe_return"], expected_return)
    np.testing.assert_allclose(wide["equal_weight_universe_nav"], np.cumprod(1 + expected_return))


def test_long_short_compounds_period_spreads_instead_of_subtracting_group_nav(example, tmp_path):
    metadata = export(example, tmp_path)
    wide = frame(metadata, "period_returns")
    curves = frame(metadata, "curve_data")
    # A 40% gain, 40% loss, then 5% loss leaves 0.798 of initial capital.
    # Subtracting cumulative group NAVs would give a different, incorrect path.
    np.testing.assert_allclose(wide["long_short_return"], [.4, -.4, -.05], atol=1e-14)
    np.testing.assert_allclose(wide["long_short_nav"], [1.4, .84, .798], atol=1e-14)
    np.testing.assert_allclose(curves["long_short_nav"], [1.4, .84, .798], atol=1e-14)
    assert wide.loc[2, "long_short_nav"] - 1 != pytest.approx(
        wide.loc[2, "Q5_nav"] - wide.loc[2, "Q1_nav"])
    assert metadata["factors"]["alpha42"]["missing_long_short_period_returns"] == 0
    # Long-short is derived from two independently sized groups; it has no fake membership row.
    long = frame(metadata, "group_period_returns")
    assert len(long) == 15
    assert set(long["group"]) == {"Q1", "Q2", "Q3", "Q4", "Q5"}


def test_direct_returns_take_priority_over_obsolete_or_inconsistent_saved_nav(example, tmp_path):
    example["results"]["alpha42"]["group_cumret"] = [[99., 99., 99.]] * 5
    example["results"]["alpha42"]["long_short_cumret"] = [99., 99., 99.]
    metadata = export(example, tmp_path)
    wide = frame(metadata, "period_returns")
    np.testing.assert_allclose(wide["Q1_return"], [-.1, .2, .05])
    np.testing.assert_allclose(wide["Q1_nav"], [.9, 1.08, 1.134])
    np.testing.assert_allclose(wide["long_short_return"], [.4, -.4, -.05], atol=1e-14)
    np.testing.assert_allclose(wide["long_short_nav"], [1.4, .84, .798], atol=1e-14)
    assert metadata["factors"]["alpha42"]["return_source"] == "group_period_returns"


def test_legacy_net_values_recover_the_same_period_returns(example, tmp_path):
    direct = frame(export(example, tmp_path / "direct"), "period_returns")
    del example["results"]["alpha42"]["group_period_returns"]
    metadata = export(example, tmp_path / "legacy")
    recovered = frame(metadata, "period_returns")
    for group in range(1, 6):
        for metric in ["return", "nav"]:
            name = f"Q{group}_{metric}"
            np.testing.assert_allclose(recovered[name], direct[name], rtol=1e-12, atol=1e-14)
    for name in ["long_short_return", "long_short_nav"]:
        np.testing.assert_allclose(recovered[name], direct[name], rtol=1e-12, atol=1e-14)
    assert metadata["factors"]["alpha42"]["return_source"] == "derived_from_group_cumret"
    assert metadata["factors"]["alpha42"]["warnings"]


def test_missing_direct_return_keeps_the_row_and_blocks_later_group_nav(example, tmp_path):
    example["results"]["alpha42"]["group_period_returns"][1][2] = None
    wide = frame(export(example, tmp_path), "period_returns")
    assert len(wide) == 3
    assert wide.loc[0, "Q3_nav"] == pytest.approx(1.1)
    assert np.isnan(wide.loc[1, "Q3_return"])
    assert wide.loc[2, "Q3_return"] == pytest.approx(.1)
    assert wide.loc[1:, "Q3_nav"].isna().all()
    assert wide["Q1_nav"].notna().all()
    assert wide.loc[1:, "equal_weight_universe_nav"].isna().all()
    # A missing middle group must not suppress the independently observed Q5-Q1 spread.
    np.testing.assert_allclose(wide["long_short_return"], [.4, -.4, -.05], atol=1e-14)
    np.testing.assert_allclose(wide["long_short_nav"], [1.4, .84, .798], atol=1e-14)


@pytest.mark.parametrize("group", [0, 4])
def test_missing_direct_long_or_short_leg_preserves_later_return_but_blocks_nav(example, tmp_path, group):
    example["results"]["alpha42"]["group_period_returns"][1][group] = None
    metadata = export(example, tmp_path)
    wide = frame(metadata, "period_returns")
    assert len(wide) == 3
    assert wide.loc[0, "long_short_nav"] == pytest.approx(1.4)
    assert np.isnan(wide.loc[1, "long_short_return"])
    assert wide.loc[2, "long_short_return"] == pytest.approx(-.05)
    assert wide.loc[1:, "long_short_nav"].isna().all()
    assert metadata["factors"]["alpha42"]["missing_long_short_period_returns"] == 1


@pytest.mark.parametrize("group", [0, 4])
def test_missing_legacy_leg_nav_does_not_join_long_short_returns_across_gap(example, tmp_path, group):
    factor = example["results"]["alpha42"]
    del factor["group_period_returns"]
    factor["group_cumret"][group][1] = None
    metadata = export(example, tmp_path)
    wide = frame(metadata, "period_returns")
    assert wide.loc[0, "long_short_return"] == pytest.approx(.4)
    assert wide.loc[0, "long_short_nav"] == pytest.approx(1.4)
    assert wide.loc[1:, "long_short_return"].isna().all()
    assert wide.loc[1:, "long_short_nav"].isna().all()
    assert metadata["factors"]["alpha42"]["missing_long_short_period_returns"] == 2


@pytest.mark.parametrize("legacy", [False, True])
def test_no_holding_periods_export_empty_long_short_columns_without_fake_points(example, tmp_path, legacy):
    factor = {"missing_diagnostics": {"rebalance_indices": []}}
    if legacy:
        factor["group_cumret"] = [[] for _ in range(5)]
    else:
        factor["group_period_returns"] = []
    example["results"] = {"alpha42": factor}
    metadata = export(example, tmp_path)
    wide = frame(metadata, "period_returns")
    curves = frame(metadata, "curve_data")
    assert wide.empty
    assert curves.empty
    assert {"long_short_return", "long_short_nav"}.issubset(wide.columns)
    assert "long_short_nav" in curves.columns
    assert frame(metadata, "group_period_returns").empty
    factor_meta = metadata["factors"]["alpha42"]
    assert factor_meta["periods"] == 0
    assert factor_meta["missing_long_short_period_returns"] == 0
    assert factor_meta["plots"] == {}
    assert "No holding periods." in factor_meta["warnings"]


def test_unavailable_legacy_group_curve_never_fabricates_observed_period_returns(example, tmp_path):
    factor = example["results"]["alpha42"]
    del factor["group_period_returns"]
    factor["group_cumret"][2] = None
    metadata = export(example, tmp_path)
    wide = frame(metadata, "period_returns")
    assert len(wide) == 3
    assert wide["Q3_return"].isna().all()
    assert wide["Q3_nav"].isna().all()
    assert wide["Q1_return"].notna().all()
    assert metadata["factors"]["alpha42"]["warnings"]


def test_missing_legacy_nav_breaks_its_adjacent_return_without_joining_across_gap(example, tmp_path):
    factor = example["results"]["alpha42"]
    del factor["group_period_returns"]
    factor["group_cumret"][2] = [1.1, None, 1.21]
    wide = frame(export(example, tmp_path), "period_returns")
    assert wide.loc[0, "Q3_return"] == pytest.approx(.1)
    assert wide.loc[1:, "Q3_return"].isna().all()
    assert wide.loc[1:, "Q3_nav"].isna().all()


@pytest.mark.parametrize("invalid", [np.nan, np.inf, 0., -1.])
def test_missing_benchmark_entry_is_not_filled_or_deleted(example, tmp_path, invalid):
    example["benchmark_open"][6] = invalid
    metadata = export(example, tmp_path)
    wide = frame(metadata, "period_returns")
    assert len(wide) == 3
    assert np.isnan(wide.loc[1, "csi500_matched_return"])
    assert wide.loc[2, "csi500_matched_return"] == pytest.approx(-.25)
    assert wide.loc[1:, "csi500_matched_nav"].isna().all()
    np.testing.assert_allclose(wide["csi500_nav"], [1.1, 1.32, 1.08])
    assert metadata["warnings"]


def test_missing_continuous_index_exit_has_a_gap_then_restores_observable_level(example, tmp_path):
    example["benchmark_close"][10] = np.nan
    wide = frame(export(example, tmp_path), "period_returns")
    assert wide.loc[0, "csi500_nav"] == pytest.approx(1.1)
    assert np.isnan(wide.loc[1, "csi500_nav"])
    assert wide.loc[2, "csi500_nav"] == pytest.approx(1.08)
    assert wide.loc[1:, "csi500_return"].isna().all()
    assert wide.loc[1:, "csi500_matched_nav"].isna().all()
    assert wide["Q1_nav"].notna().all()


@pytest.mark.parametrize("indices", [[-1, 5, 10], [0, 5, 12], [0, 5, 5], [5, 0, 10]])
def test_invalid_signal_indices_fail_instead_of_misdating_curves(example, tmp_path, indices):
    example["results"]["alpha42"]["missing_diagnostics"]["rebalance_indices"] = indices
    with pytest.raises(ValueError):
        export(example, tmp_path)


def test_unsorted_market_dates_are_rejected(example, tmp_path):
    example["dates"][[3, 4]] = example["dates"][[4, 3]]
    with pytest.raises(ValueError):
        export(example, tmp_path)


def test_benchmark_array_shape_must_match_market_dates(example, tmp_path):
    with pytest.raises(ValueError):
        export(example, tmp_path, benchmark_open=example["benchmark_open"][:-1])


def test_reporting_does_not_mutate_original_results_or_price_arrays(example, tmp_path):
    snapshot = json.dumps(example["results"], sort_keys=True, allow_nan=True)
    prices = {name: example[name].copy() for name in ("benchmark_open", "benchmark_close")}
    dates = example["dates"].copy()
    export(example, tmp_path)
    assert json.dumps(example["results"], sort_keys=True, allow_nan=True) == snapshot
    for name, expected in prices.items():
        np.testing.assert_array_equal(example[name], expected)
    np.testing.assert_array_equal(example["dates"], dates)


def test_two_factor_exports_keep_all_group_rows_and_a_reproducible_manifest(example, tmp_path):
    example["results"]["alpha70"] = copy.deepcopy(example["results"]["alpha42"])
    metadata = export(example, tmp_path)
    assert metadata["horizon"] == 5
    assert metadata["n_factors"] == 2
    assert set(metadata["factors"]) == {"alpha42", "alpha70"}
    long = frame(metadata, "group_period_returns")
    assert len(long) == 2 * 3 * 5
    assert long.groupby("factor").size().to_dict() == {"alpha42": 15, "alpha70": 15}
    assert all(details["periods"] == 3 for details in metadata["factors"].values())
    saved = json.loads(Path(metadata["files"]["manifest"]).read_text(encoding="utf-8"))
    assert saved == metadata
    for key in ["period_returns", "group_period_returns", "curve_data", "manifest"]:
        assert Path(metadata["files"][key]).is_absolute()
        assert Path(metadata["files"][key]).is_file()
    curves = frame(metadata, "curve_data")
    assert len(curves) == 6
    np.testing.assert_allclose(curves["Q1_nav"], [0.9, 1.08, 1.134] * 2)


def test_png_and_offline_gallery_smoke_starts_at_zero_cumulative_return(example, tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    from matplotlib.axes import Axes

    captured = []
    original_plot = Axes.plot

    def capture_plot(self, *args, **kwargs):
        lines = original_plot(self, *args, **kwargs)
        captured.extend(lines)
        return lines

    monkeypatch.setattr(Axes, "plot", capture_plot)
    metadata = export(example, tmp_path, make_plots=True)
    plots = metadata["factors"]["alpha42"]["plots"]
    assert set(plots) == {"continuous", "matched"}
    for path in plots.values():
        path = Path(path)
        assert path.is_file()
        assert path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
        assert path.stat().st_size > 1000
    gallery = Path(metadata["files"]["gallery"])
    html = gallery.read_text(encoding="utf-8")
    assert "alpha42" in html
    assert "<img" in html.lower()
    assert "https://" not in html.lower()
    assert "http://" not in html.lower()
    # Each benchmark view shows five groups, one index, then the Q5-Q1 spread.
    # NAV 1 is 0% cumulative return.
    assert len(captured) == 14
    for line in captured:
        values = np.asarray(line.get_ydata(), dtype=float)
        assert len(values) == 4
        assert values[0] == pytest.approx(0.)
        assert values[0] + 1 == pytest.approx(1.)
        assert pd.Timestamp(line.get_xdata()[0]) == pd.Timestamp(example["dates"][1])
    np.testing.assert_allclose(captured[0].get_ydata(), [0., -.1, .08, .134], atol=1e-14)
    np.testing.assert_allclose(captured[5].get_ydata(), [0., .1, .32, .08], atol=1e-14)
    np.testing.assert_allclose(captured[12].get_ydata(), [0., .1, .2, -.1], atol=1e-14)
    for index in [6, 13]:
        np.testing.assert_allclose(captured[index].get_ydata(), [0., .4, -.16, -.202], atol=1e-14)
        assert "Q5" in captured[index].get_label()
        assert "Q1" in captured[index].get_label()
