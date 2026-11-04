# coding=utf-8
"""Export saved Step4 period returns and CSI 500 curves without recalculation."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from config.settings import DATA_PROCESSED, DATA_RAW, OUTPUT
from src.data.backtest_reporting import export_backtest_curves


def load_benchmark(calendar, path):
    """Reindex real index quotes; never fill absent dates or endpoint values."""
    quotes = pd.read_parquet(path)
    if 'trade_date' not in quotes or 'open' not in quotes or 'close' not in quotes:
        raise ValueError('Index file must contain trade_date, open, and close columns.')
    dates = pd.to_datetime(quotes['trade_date']).dt.normalize()
    if dates.isna().any():
        raise ValueError('Invalid CSI 500 quote dates; resolve them before plotting.')
    if dates.duplicated().any():
        raise ValueError('Duplicate CSI 500 quote dates; resolve them before plotting.')
    aligned = quotes.assign(trade_date=dates).set_index('trade_date').reindex(calendar)
    return (pd.to_numeric(aligned['open'], errors='coerce').to_numpy(dtype=float),
            pd.to_numeric(aligned['close'], errors='coerce').to_numpy(dtype=float))


def _positive_days(value, label):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f'{label} must be a positive integer number of trading days.')
    return int(value)


def infer_horizon(results, calendar, override=None):
    """Use saved endpoints/metadata; a legacy result without either is five-day.

    Signal spacing does not determine a holding window: missing signal periods
    and overlapping holdings can have different spacing. Date offsets below use
    the complete market calendar, never elapsed calendar days.
    """
    calendar = pd.DatetimeIndex(pd.to_datetime(calendar)).normalize()
    if calendar.hasnans or calendar.has_duplicates or not calendar.is_monotonic_increasing:
        raise ValueError('The full market calendar must contain unique increasing valid dates.')
    if not isinstance(results, dict):
        raise ValueError('Saved results must be a factor-to-result mapping.')
    requested = None if override is None else _positive_days(override, '--horizon')
    horizons = {}
    for name, result in results.items():
        if not result:
            continue
        if not isinstance(result, dict):
            raise ValueError(f'{name}: factor result must be a mapping.')
        evidence = []
        for field in ('holding_period_days', 'rebalance_days'):
            if field in result:
                evidence.append(_positive_days(result[field], f'{name}: {field}'))
        if 'holding_periods' in result:
            periods = result['holding_periods']
            if not isinstance(periods, list):
                raise ValueError(f'{name}: holding_periods must be a list.')
            if 'total_periods' in result and result['total_periods'] != len(periods):
                raise ValueError(f'{name}: holding_periods disagrees with total_periods.')
            saved_signals = result.get('missing_diagnostics', {}).get('rebalance_indices')
            if saved_signals is not None:
                if not isinstance(saved_signals, list) or len(saved_signals) != len(periods):
                    raise ValueError(f'{name}: holding_periods disagrees with rebalance_indices.')
            for i, period in enumerate(periods):
                if not isinstance(period, dict) or not all(
                        field in period for field in ('signal_date', 'entry_date', 'exit_date')):
                    raise ValueError(f'{name}: every holding period needs signal, entry, and exit dates.')
                try:
                    dates = pd.DatetimeIndex([
                        pd.Timestamp(period[field])
                        for field in ('signal_date', 'entry_date', 'exit_date')]).normalize()
                    positions = calendar.get_indexer(dates)
                except (TypeError, ValueError) as exc:
                    raise ValueError(f'{name}: invalid saved holding-period dates.') from exc
                signal, entry, exit_ = positions.tolist()
                if dates.hasnans or (positions < 0).any():
                    raise ValueError(f'{name}: holding-period date is absent from the full market calendar.')
                if entry != signal + 1 or exit_ < entry:
                    raise ValueError(f'{name}: saved endpoints must be entry t+1 and exit t+horizon.')
                if saved_signals is not None:
                    saved_signal = saved_signals[i]
                    if (isinstance(saved_signal, bool) or not isinstance(saved_signal, int)
                            or saved_signal != signal):
                        raise ValueError(f'{name}: signal_date disagrees with rebalance_indices.')
                evidence.append(exit_ - signal)
        # Schema 3 predates saved holding windows and always used five days.
        unique = set(evidence or [5])
        if len(unique) != 1:
            raise ValueError(f'{name}: inconsistent holding horizons in saved metadata/endpoints: {sorted(unique)}.')
        horizons[name] = unique.pop()
    unique = set(horizons.values())
    if len(unique) > 1:
        raise ValueError(f'Mixed holding horizons cannot share one export: {horizons}.')
    inferred = unique.pop() if unique else 5
    if requested is not None and requested != inferred:
        raise ValueError(f'--horizon={requested} disagrees with the saved {inferred}-day holding window.')
    return inferred


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=OUTPUT / 'backtest_results.json')
    parser.add_argument('--output-dir', type=Path, default=OUTPUT)
    parser.add_argument('--horizon', type=int, help='Validate the saved holding window against this number of trading days.')
    parser.add_argument('--no-plots', action='store_true', help='Only export CSV/manifest; no matplotlib needed.')
    args = parser.parse_args(argv)
    with args.results.open('r', encoding='utf-8-sig') as stream:
        results = json.load(stream)
    calendar = pd.DatetimeIndex(pd.to_datetime(np.load(DATA_PROCESSED / 'dates.npy', allow_pickle=True)))
    horizon = infer_horizon(results, calendar, override=args.horizon)
    try:
        opens, closes = load_benchmark(calendar, DATA_RAW / 'index_500.parquet')
    except (FileNotFoundError, OSError) as error:
        print(f'WARNING: CSI 500 file unavailable ({error}); group returns will still be exported.', flush=True)
        opens = closes = np.full(len(calendar), np.nan)
    manifest = export_backtest_curves(results, calendar, opens, closes, args.output_dir,
                                      horizon=horizon, make_plots=not args.no_plots)
    print(f"Exported {manifest['n_factors']} factors: {manifest['files']['period_returns']}", flush=True)
    print(f"Curve gallery: {manifest['files']['gallery']}", flush=True)
    if manifest['warnings']:
        print(f"Diagnostics: {len(manifest['warnings'])} warnings; see {manifest['files']['manifest']}", flush=True)
    return manifest


if __name__ == '__main__':
    main()
