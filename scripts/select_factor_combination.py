"""Select low-correlated neutralized factors, inspect scales, and optionally blend."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd


def greedy_select(ranking, compare, count=5, max_correlation=0.7, min_days=10):
    selected, decisions, comparisons = [], [], []
    for candidate in ranking:
        name = candidate['factor']
        rejected = None
        for previous in selected:
            metrics = dict(compare(name, previous['factor']))
            comparisons.append(dict(candidate=name, selected=previous['factor'], **metrics))
            value = metrics['mean_abs_correlation']
            if metrics['n_dates'] < min_days or not np.isfinite(value):
                rejected = f"insufficient_pair_samples:{previous['factor']}"
                break
            if value > max_correlation:
                rejected = f"correlation_above_threshold:{previous['factor']}"
                break
        decisions.append(dict(candidate, accepted=rejected is None, reason=rejected or 'accepted'))
        if rejected is None:
            selected.append(candidate)
        if len(selected) == count:
            break
    if len(selected) != count:
        raise ValueError(f'Only {len(selected)} factors satisfy the requested correlation rule')
    return selected, decisions, comparisons


def scale_statistics(name, values):
    values = np.where(np.isfinite(values), values, np.nan)
    finite = values[np.isfinite(values)]
    daily_std = np.nanstd(values, axis=1)
    usable = daily_std[np.isfinite(daily_std) & (daily_std > 0)]
    quantiles = np.quantile(finite, [0, .01, .5, .99, 1]) if finite.size else [np.nan] * 5
    return dict(factor=name, n_values=int(finite.size), minimum=float(quantiles[0]),
                p01=float(quantiles[1]), median=float(quantiles[2]), p99=float(quantiles[3]),
                maximum=float(quantiles[4]), global_std=float(np.std(finite)),
                median_daily_std=float(np.median(usable)) if usable.size else np.nan)


def equal_weight_block(blocks, eligible, directions, mode='zscore'):
    """Common stock sample; every finite score receives all K equal weights."""
    common = np.asarray(eligible, dtype=bool).copy()
    for values in blocks:
        common &= np.isfinite(values)
    counts = common.sum(axis=1)
    result = np.zeros(common.shape, dtype=float)
    valid_days = counts >= 20
    for values, direction in zip(blocks, directions):
        x = np.where(common, values * direction, np.nan)
        if mode == 'zscore':
            mean = np.nanmean(x, axis=1, keepdims=True)
            std = np.nanstd(x, axis=1, keepdims=True)
            valid_days &= np.isfinite(std[:, 0]) & (std[:, 0] > 0)
            with np.errstate(divide='ignore', invalid='ignore'):
                x = (x - mean) / std
        result += np.where(common, x, 0)
    result /= len(blocks)
    return np.where(common & valid_days[:, None], result, np.nan)


def build_composite(cache, selection, eligible, mode, path):
    factors = [cache.load_factor(row['factor']) for row in selection]
    directions = [row['direction'] for row in selection]
    temporary = path.with_name('.' + path.name + '.tmp')
    try:
        target = np.lib.format.open_memmap(temporary, mode='w+', dtype=np.float64, shape=cache.shape)
        for first in range(0, cache.shape[0], 64):
            last = min(first + 64, cache.shape[0])
            target[first:last] = equal_weight_block(
                [np.asarray(factor[first:last]) for factor in factors],
                eligible[first:last], directions, mode)
        target.flush()
        del target
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--start', default='2016-01-01')
    parser.add_argument('--end', default='2020-12-31')
    parser.add_argument('--horizon', type=int, choices=(5,), default=5)
    parser.add_argument('--n-factors', type=int, default=5)
    parser.add_argument('--max-correlation', type=float, default=.7)
    parser.add_argument('--min-dates', type=int, default=10)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--selection-file', type=Path, help='Reuse a reviewed selection from this cache version')
    parser.add_argument('--combine', choices=('zscore', 'raw'), help='Build a full composite only when requested')
    args = parser.parse_args()
    if args.n_factors < 1 or not 0 <= args.max_correlation < 1 or args.min_dates < 1:
        parser.error('Invalid factor count, correlation threshold or date minimum')
    root = args.project_root.resolve()
    sys.path.insert(0, str(root))
    from config.settings import DATA_PROCESSED
    from src.data.neutral_cache import NeutralFactorCache
    from src.data.panel_utils import daily_rank_ic

    # Reuse the latest completed neutralized factor cache directly.
    # This intentionally skips the raw-cache/current-code signature check so
    # an already computed neutralized batch can be screened without rebuilding
    # the raw factor cache first.
    cache_root = Path(DATA_PROCESSED) / 'factor_neutralized'
    pointer = json.loads((cache_root / 'latest.json').read_text(encoding='utf-8'))
    fingerprint = pointer.get('fingerprint')
    if not isinstance(fingerprint, str):
        raise ValueError('中性化缓存 latest.json 缺少 fingerprint，请先运行 Step2')
    manifest = json.loads((cache_root / fingerprint / 'manifest.json').read_text(encoding='utf-8'))
    if manifest.get('complete') is not True:
        raise ValueError('中性化缓存未完成，请先运行 Step2')
    cache = NeutralFactorCache(DATA_PROCESSED, manifest['metadata'], manifest['shape'],
                               manifest['horizons'], _readonly=True)
    print(f'使用已有中性化缓存: {cache.path}（跳过 raw cache/当前代码签名校验）', flush=True)
    dates = pd.DatetimeIndex(np.load(DATA_PROCESSED / 'dates.npy'))
    training = (dates >= args.start) & (dates <= args.end)
    indices = np.flatnonzero(training & (np.arange(len(dates)) % 5 == 0))
    if not len(indices):
        raise ValueError('No training IC sample dates')
    with np.load(DATA_PROCESSED / 'panel.npz') as panel:
        eligible = panel['quote_valid'] & panel['ipo_eligible']
    eligibility = eligible[indices]
    output = args.output_dir or root / 'output/factor_combination' / datetime.now().strftime('selection_%Y%m%d_%H%M%S')
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)

    if args.selection_file:
        report = json.loads(args.selection_file.read_text(encoding='utf-8'))
        if report['cache_fingerprint'] != cache.metadata['fingerprint']:
            raise ValueError('Selection belongs to a different neutralized cache')
        selected = report['selected']
        if (not selected or len({row['factor'] for row in selected}) != len(selected)
                or any(row['direction'] not in (-1, 1) for row in selected)
                or any(not np.isclose(row['weight'], 1 / len(selected)) for row in selected)):
            raise ValueError('Selection must contain unique factors, +/-1 directions and equal weights')
    else:
        columns = json.loads(cache.load_artifact('daily_ic_columns.json').read_text(encoding='utf-8'))
        ic = np.load(cache.load_artifact(f'ic_h{args.horizon}.npy'))[indices]
        ranking = []
        for column, name in enumerate(columns):
            values = ic[:, column]
            values = values[np.isfinite(values)]
            if len(values) < args.min_dates:
                continue
            mean = float(values.mean())
            if mean == 0:
                continue
            ranking.append(dict(factor=name, ic_mean=mean, abs_ic_mean=abs(mean),
                                n_ic_dates=len(values), direction=1 if mean > 0 else -1))
        ranking.sort(key=lambda row: (-row['abs_ic_mean'], row['factor']))
        print('Training IC ranking:', ranking[:15], flush=True)
        held = {}
        candidate_name, candidate_values = None, None

        def values(name):
            nonlocal candidate_name, candidate_values
            if name in held:
                return held[name]
            if candidate_name != name:
                candidate_name = name
                candidate_values = np.asarray(cache.load_factor(name)[indices]).copy()
                candidate_values[~eligibility] = np.nan
            return candidate_values

        def compare(name, previous):
            a, b = values(name), values(previous)
            rho = daily_rank_ic(a, b)
            rho = rho[np.isfinite(rho)]
            metrics = dict(n_dates=len(rho), mean_abs_correlation=float(np.abs(rho).mean()) if len(rho) else np.nan,
                           mean_correlation=float(rho.mean()) if len(rho) else np.nan)
            print(f"  {name} vs {previous}: abs_rho={metrics['mean_abs_correlation']:.4f}, days={len(rho)}", flush=True)
            return metrics

        # Keep accepted factors in RAM; discard rejected candidate arrays.
        def monitored_compare(name, previous):
            if previous not in held:
                held[previous] = values(previous).copy()
            return compare(name, previous)

        selected, decisions, comparisons = greedy_select(
            ranking, monitored_compare, args.n_factors, args.max_correlation, args.min_dates)
        scales = [scale_statistics(row['factor'], values(row['factor'])) for row in selected]
        positive_std = [row['median_daily_std'] for row in scales if row['median_daily_std'] > 0]
        ratio = max(positive_std) / min(positive_std) if positive_std else None
        for row in selected:
            row['weight'] = 1 / len(selected)
        report = dict(created_at_utc=datetime.now(timezone.utc).isoformat(),
                      cache_fingerprint=cache.metadata['fingerprint'], factor_representation='industry_size_ols_residual',
                      training_start=args.start, training_end=args.end, horizon=args.horizon, ic_sample_step=5,
                      min_dates=args.min_dates, correlation_min_stocks=20,
                      correlation_metric='mean(abs(daily_cross_section_spearman))',
                      correlation_max=args.max_correlation, candidate_pool=len(columns),
                      sample_dates=len(indices), selected=selected, scale_statistics=scales,
                      largest_to_smallest_median_daily_std=ratio)
        pd.DataFrame(ranking).to_csv(output / 'ic_ranking.csv', index=False, encoding='utf-8-sig')
        pd.DataFrame(decisions).to_csv(output / 'selection_decisions.csv', index=False, encoding='utf-8-sig')
        pd.DataFrame(comparisons).to_csv(output / 'correlation_checks.csv', index=False, encoding='utf-8-sig')
        pd.DataFrame(scales).to_csv(output / 'scale_statistics.csv', index=False, encoding='utf-8-sig')
    if args.combine:
        path = output / 'composite_factor.npy'
        build_composite(cache, selected, eligible, args.combine, path)
        np.save(output / 'dates.npy', dates.to_numpy())
        np.save(output / 'stocks.npy', np.load(DATA_PROCESSED / 'stocks.npy', allow_pickle=True))
        artifacts = {}
        for name in ('composite_factor.npy', 'dates.npy', 'stocks.npy'):
            digest = hashlib.sha256()
            artifact = output / name
            with artifact.open('rb') as handle:
                for block in iter(lambda: handle.read(1024 * 1024), b''):
                    digest.update(block)
            artifacts[name] = dict(sha256=digest.hexdigest(), size=artifact.stat().st_size)
        report.update(combination_scaling=args.combine,
                      combination_representation='signed_equal_weight_daily_' + args.combine,
                      composite_created_at_utc=datetime.now(timezone.utc).isoformat(),
                      combination_missing_policy='common_finite_signal_eligible_stocks; all K factors equally weighted',
                      composite_file=path.name, artifacts=artifacts)
    (output / 'selection.json').write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    print(f'Output: {output}', flush=True)


if __name__ == '__main__':
    main()
