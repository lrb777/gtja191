"""Export dated, auditable five-group return curves without rerunning factors.

All returns are fractions, all ``*_nav`` values start from capital 1.  Missing
periods remain in the exports.  A cumulative strategy never skips a missing
return; the continuous index can resume after a missing quote because its NAV
is independently observable relative to the original entry price.
"""
from __future__ import annotations

import html
import json
import os
from pathlib import Path
import re
import tempfile

import numpy as np
import pandas as pd


_GROUPS = tuple(f'Q{i}' for i in range(1, 6))


def _atomic_text(path, contents):
    path = Path(path)
    fd, tmp = tempfile.mkstemp(prefix='.' + path.name + '.', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8', newline='') as stream:
            stream.write(contents)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def _vector(values, length, label):
    a = np.asarray(values, dtype=np.float64)
    if a.ndim == 2 and a.shape[1] > 0:
        first = a[:, 0]
        if not np.all((a == first[:, None]) | (np.isnan(a) & np.isnan(first[:, None]))):
            raise ValueError(f'{label} columns must be identical.')
        a = first
    if a.ndim != 1 or len(a) != length:
        raise ValueError(f'{label} must have one value for every market date.')
    return np.where(np.isfinite(a) & (a > 0), a, np.nan)


def _cumulate(returns):
    """A missing holding-period return makes subsequent capital unknown."""
    with np.errstate(invalid='ignore', over='ignore'):
        nav = np.cumprod(1.0 + np.asarray(returns, dtype=np.float64), axis=0)
    return np.where(np.isfinite(nav), nav, np.nan)


def _period_matrix(result, n):
    if 'group_period_returns' in result:
        values = np.asarray(result['group_period_returns'], dtype=np.float64)
        if n == 0 and values.size == 0:
            values = np.empty((0, 5))
        if values.shape != (n, 5):
            raise ValueError('group_period_returns must have shape (periods, 5).')
        return np.where(np.isfinite(values), values, np.nan), 'group_period_returns'
    paths = result.get('group_cumret')
    if not isinstance(paths, (list, tuple)) or len(paths) != 5:
        raise ValueError('A factor needs group_period_returns or five group_cumret NAV paths.')
    nav = np.full((n, 5), np.nan)
    for g, path in enumerate(paths):
        if path is None:
            continue
        a = np.asarray(path, dtype=np.float64)
        if a.shape != (n,):
            raise ValueError('Each group_cumret path must have one NAV per period.')
        nav[:, g] = np.where(np.isfinite(a), a, np.nan)
    previous = np.vstack([np.ones((1, 5)), nav[:-1]]) if n else nav.copy()
    with np.errstate(invalid='ignore', divide='ignore', over='ignore'):
        returns = nav / previous - 1.0
    return np.where(np.isfinite(returns), returns, np.nan), 'derived_from_group_cumret'


def _diagnostic_matrix(diagnostics, name, n):
    value = diagnostics.get(name)
    if value is None:
        return np.full((n, 5), np.nan)
    a = np.asarray(value, dtype=np.float64)
    if n == 0 and a.size == 0:
        a = np.empty((0, 5))
    if a.shape != (n, 5):
        raise ValueError(f'{name} must have shape (periods, 5).')
    return np.where(np.isfinite(a), a, np.nan)


def _benchmarks(open_prices, close_prices, signals, horizon):
    n = len(signals)
    if not n:
        return {key: np.empty(0) for key in ('return', 'nav', 'matched_return', 'matched_nav')}
    entry = signals + 1
    exit_ = signals + horizon
    exit_closes = close_prices[exit_]
    previous_close = np.r_[open_prices[entry[0]], exit_closes[:-1]]
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        continuous_return = exit_closes / previous_close - 1.0
        continuous_nav = exit_closes / open_prices[entry[0]]
        matched_return = exit_closes / open_prices[entry] - 1.0
    clean = lambda a: np.where(np.isfinite(a), a, np.nan)
    matched_return = clean(matched_return)
    return {'return': clean(continuous_return), 'nav': clean(continuous_nav),
            'matched_return': matched_return, 'matched_nav': _cumulate(matched_return)}


def _font():
    """Prefer installed fonts that support Chinese chart labels."""
    from matplotlib import font_manager
    available = {font.name for font in font_manager.fontManager.ttflist}
    for name in ('Microsoft YaHei', 'SimHei', 'Noto Sans CJK SC', 'DejaVu Sans'):
        if name in available:
            return name
    return 'sans-serif'


def _plot_factor(name, frame, metadata, folder, horizon, initial_benchmark_known):
    try:
        import matplotlib
    except ImportError as exc:
        raise RuntimeError('绘图需要Matplotlib，请在项目环境运行 python -m pip install -r requirements-plot.txt') from exc
    matplotlib.use('Agg', force=True)
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    from matplotlib.ticker import PercentFormatter

    paths = {}
    if frame.empty:
        return paths
    point_dates = pd.to_datetime([frame.iloc[0]['entry_date']] + frame['exit_date'].tolist())
    colors = ('#466b9d', '#6f8e73', '#c7a24b', '#bf7c5b', '#a34850')
    for mode, suffix, bench_column, subtitle in (
        ('continuous', '', 'csi500_nav', '中证500：连续持有'),
        ('matched', '_matched', 'csi500_matched_nav',
         f'中证500：按相同{horizon}日持有窗口计算（买入开盘至退出收盘）'),
    ):
        with plt.rc_context({'font.family': _font(), 'axes.unicode_minus': False}):
            fig, ax = plt.subplots(figsize=(12.8, 7.2), layout='constrained')
            for group, color in zip(_GROUPS, colors):
                nav = np.r_[1.0, frame[group + '_nav'].to_numpy(dtype=float)]
                ax.plot(point_dates, nav - 1.0, label=group, color=color, linewidth=1.6)
            initial = 1.0 if initial_benchmark_known else np.nan
            benchmark = np.r_[initial, frame[bench_column].to_numpy(dtype=float)]
            ax.plot(point_dates, benchmark - 1.0, color='#222222', linestyle='--',
                    linewidth=2.0, label='中证500')
            long_short = np.r_[1.0, frame['long_short_nav'].to_numpy(dtype=float)]
            ax.plot(point_dates, long_short - 1.0, color='#7848a4', linestyle='-.',
                    linewidth=2.2, label='Q5−Q1 多空')
            title = (f'{name}：五分组及多空累计收益曲线\n{subtitle}\n'
                     f"信号日期：{frame.iloc[0]['signal_date']} 至 {frame.iloc[-1]['signal_date']}；"
                     f"持有日期：{frame.iloc[0]['entry_date']} 至 {frame.iloc[-1]['exit_date']}")
            ax.set_title(title, fontsize=13, pad=12)
            ax.set_ylabel('累计收益率（%）')
            ax.set_xlabel('持仓周期结束日期（起点为首个买入日开盘）')
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0))
            locator = mdates.AutoDateLocator(minticks=5, maxticks=10)
            ax.xaxis.set_major_locator(locator)
            ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
            ax.grid(alpha=0.22)
            ax.axhline(0, color='grey', linewidth=0.7)
            ax.legend(ncol=7, loc='upper left', fontsize=9)
            fig.get_layout_engine().set(rect=(0, .06, 1, .94))
            fig.text(.5, .018,
                     '组内等权；多空为每期Q5−Q1后复利；停牌末价估值、期末假设结算；'
                     '未扣交易费用；缺失收益不补齐。',
                     ha='center', fontsize=9, color='#555555')
            if not np.isfinite(frame[bench_column].to_numpy(dtype=float)).any():
                ax.text(.5, .5, '中证500收益端点缺失', transform=ax.transAxes,
                        ha='center', color='#aa3333')
            path = folder / f'{name}_vs_csi500{suffix}.png'
            fd, temporary = tempfile.mkstemp(prefix='.' + path.stem, suffix='.png', dir=folder)
            os.close(fd)
            try:
                fig.savefig(temporary, dpi=150)
                os.replace(temporary, path)
            finally:
                plt.close(fig)
                if os.path.exists(temporary):
                    os.unlink(temporary)
            paths[mode] = str(path)
    return paths


def _gallery(factors):
    available = {name: meta['plots'] for name, meta in factors.items() if meta['plots']}
    options = ''.join(f'<option value="{html.escape(name, quote=True)}">{html.escape(name)}</option>'
                      for name in available)
    image_paths = {name: {mode: Path(path).name for mode, path in paths.items()}
                   for name, paths in available.items()}
    paths_json = json.dumps(image_paths, ensure_ascii=True).replace('<', '\\u003c')
    return '''<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>五分组、多空与中证500收益曲线</title><style>
body{font:16px/1.7 system-ui,"Microsoft YaHei",sans-serif;max-width:1400px;margin:24px auto;padding:0 20px;background:#fafafa;color:#222}
h1{font-size:25px}select{font:inherit;padding:5px 10px;margin:0 20px 10px 6px}img{width:100%;background:white;border:1px solid #ddd}p{color:#555}a{color:#28609b}
</style><h1>五分组、多空与中证500累计收益曲线</h1>
<p>每个点对应一个持仓周期的期末，起点为首个买入日。组内等权、停牌末价估值、期末假设结算，未扣交易费用。缺失端点不补齐。</p>
<p>多空每期收益率为Q5收益率减Q1收益率，累计净值为各期（1＋多空收益率）连乘，与回测汇总的多空口径一致。</p>
<label>因子<select id="factor">''' + options + '''</select></label>
<label>中证500口径<select id="mode"><option value="continuous">连续持有（主图）</option><option value="matched">相同持有窗口复利（对照）</option></select></label>
<p>连续持有包含相邻持有周期之间的隔夜涨跌；同窗口口径每期按买入开盘至退出收盘计算，与分组持有窗口对应。</p>
<img id="chart" alt="五分组、多空与中证500累计收益曲线"><p id="status"></p>
<p><a href="../backtest_period_returns.csv">逐期宽表 CSV</a> · <a href="../backtest_group_period_returns.csv">分组逐期明细 CSV</a> · <a href="../backtest_curve_data.csv">曲线净值 CSV</a> · <a href="../backtest_curve_manifest.json">生成说明与告警</a></p>
<script>const files=''' + paths_json + ''';
function update(){const f=document.getElementById('factor').value,m=document.getElementById('mode').value;
const p=files[f]&&files[f][m],im=document.getElementById('chart');im.hidden=!p;
if(p){im.src=p;document.getElementById('status').textContent=f+' / '+m;}else{document.getElementById('status').textContent='本次未生成图片，请检查依赖或生成说明。';}}
document.getElementById('factor').onchange=update;document.getElementById('mode').onchange=update;update();</script></html>'''


def export_backtest_curves(results, dates, benchmark_open, benchmark_close, output_dir,
                           horizon=5, make_plots=True):
    """Write group/long-short returns, NAVs, diagnostics, and seven-line PNGs.

    ``results`` is the Step4 factor-name mapping.  Signal indices are read from
    each factor's ``missing_diagnostics.rebalance_indices``; entry is ``t+1``
    and exit is ``t+horizon`` on the supplied full market calendar.  The input
    mapping is never modified.  Invalid structural inputs raise ValueError;
    unavailable benchmark observations only add warnings.
    """
    if isinstance(horizon, (bool, np.bool_)) or not isinstance(horizon, (int, np.integer)) or horizon < 1:
        raise ValueError('horizon must be a positive integer.')
    if not isinstance(results, dict):
        raise ValueError('results must be a factor-name mapping.')
    calendar = pd.DatetimeIndex(pd.to_datetime(np.asarray(dates)))
    if calendar.hasnans or calendar.has_duplicates or not calendar.is_monotonic_increasing:
        raise ValueError('Market dates must be finite, unique, and increasing.')
    opens = _vector(benchmark_open, len(calendar), 'benchmark_open')
    closes = _vector(benchmark_close, len(calendar), 'benchmark_close')
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    folder = output / 'backtest_curves'
    folder.mkdir(parents=True, exist_ok=True)
    manifest = {
        'schema_version': 2, 'horizon': int(horizon), 'benchmark_index': '000905.SH',
        'n_factors': 0, 'factors': {}, 'warnings': [], 'files': {},
        'units': {'returns': 'fraction', 'nav': 'initial capital = 1'},
        'benchmark_definitions': {
            'continuous': 'First entry open to each exit close; period returns use previous exit close.',
            'matched': 'Each exit close / its entry open - 1, compounded without skipping missing periods.',
        },
        'long_short_definition': {
            'return': 'Q5_return - Q1_return each period, matching Step4; no division by two.',
            'nav': 'Compounded product of (1 + long_short_return), with initial capital 1.',
        },
        'assumptions': ['Five equal-count signal groups, independently equal-weighted.',
                        'Research period-end settlement at last available close; no transaction costs.',
                        'Signal t; entry t+1 open; exit t+horizon close; no benchmark forward fill.',
                        'Missing strategy returns invalidate subsequent compounded NAV.',
                        'Continuous benchmark NAV may resume after a quote gap relative to its known initial open.'],
    }
    wide_frames, long_rows = [], []
    for name, result in results.items():
        if not result:
            manifest['warnings'].append(f'{name}: empty factor result skipped.')
            continue
        if not isinstance(name, str) or not re.fullmatch(r'[A-Za-z0-9_-]+', name):
            raise ValueError('Factor names must contain only letters, numbers, underscores, or hyphens.')
        diagnostics = result.get('missing_diagnostics', {})
        raw_signals = np.asarray(diagnostics.get('rebalance_indices', []))
        if raw_signals.ndim != 1 or (raw_signals.size and
                (raw_signals.dtype.kind not in 'iu' or raw_signals.dtype.kind == 'b')):
            raise ValueError(f'{name}: rebalance_indices must be one-dimensional integer indices.')
        signals = raw_signals.astype(np.int64)
        if signals.size and (signals.min() < 0 or signals.max() + horizon >= len(calendar)
                             or np.any(np.diff(signals) <= 0)):
            raise ValueError(f'{name}: signal indices must increase and all entry/exit dates must exist.')
        n = len(signals)
        if 'total_periods' in result and result['total_periods'] != n:
            raise ValueError(f'{name}: total_periods disagrees with rebalance_indices.')
        returns, source = _period_matrix(result, n)
        nav = _cumulate(returns)
        with np.errstate(invalid='ignore', over='ignore'):
            long_short_returns = returns[:, 4] - returns[:, 0]
        long_short_returns = np.where(np.isfinite(long_short_returns), long_short_returns, np.nan)
        long_short_nav = _cumulate(long_short_returns)
        sizes = _diagnostic_matrix(diagnostics, 'group_sizes', n)
        cash = _diagnostic_matrix(diagnostics, 'group_cash_entries', n)
        stale = _diagnostic_matrix(diagnostics, 'group_stale_settlements', n)
        benchmark = _benchmarks(opens, closes, signals, horizon)
        warnings = []
        if source != 'group_period_returns':
            warnings.append('Period returns derived from stored NAV ratios; an entirely missing NAV path cannot be reconstructed.')
        if not n:
            warnings.append('No holding periods.')
        for key in ('return', 'nav', 'matched_return', 'matched_nav'):
            missing = int((~np.isfinite(benchmark[key])).sum())
            if missing:
                warnings.append(f'CSI 500 {key}: {missing}/{n} values unavailable; no filling applied.')
        if not np.isfinite(sizes).all():
            warnings.append('Group sizes unavailable for some periods; equal-weight universe baseline is unavailable there.')
        weights_valid = np.isfinite(sizes).all(axis=1) & (sizes >= 0).all(axis=1) & (sizes.sum(axis=1) > 0)
        valid = weights_valid & np.isfinite(returns).all(axis=1)
        universe_returns = np.full(n, np.nan)
        universe_returns[valid] = ((returns[valid] * sizes[valid]).sum(axis=1) /
                                   sizes[valid].sum(axis=1))
        frame = pd.DataFrame({
            'factor': [name] * n, 'period': np.arange(1, n + 1),
            'signal_date': calendar[signals].strftime('%Y-%m-%d'),
            'entry_date': calendar[signals + 1].strftime('%Y-%m-%d'),
            'exit_date': calendar[signals + horizon].strftime('%Y-%m-%d'),
        })
        for g, group in enumerate(_GROUPS):
            frame[group + '_return'] = returns[:, g]
            frame[group + '_nav'] = nav[:, g]
        frame['long_short_return'] = long_short_returns
        frame['long_short_nav'] = long_short_nav
        frame['csi500_return'] = benchmark['return']
        frame['csi500_nav'] = benchmark['nav']
        frame['csi500_matched_return'] = benchmark['matched_return']
        frame['csi500_matched_nav'] = benchmark['matched_nav']
        frame['equal_weight_universe_return'] = universe_returns
        frame['equal_weight_universe_nav'] = _cumulate(universe_returns)
        wide_frames.append(frame)
        for i, row in enumerate(frame.itertuples(index=False)):
            for g, group in enumerate(_GROUPS):
                long_rows.append({'factor': name, 'group': group, 'period': i + 1,
                                  'signal_date': row.signal_date, 'entry_date': row.entry_date,
                                  'exit_date': row.exit_date, 'size': sizes[i, g],
                                  'return': returns[i, g], 'nav': nav[i, g],
                                  'cash_slots': cash[i, g], 'stale_slots': stale[i, g]})
        meta = {'periods': n, 'return_source': source, 'warnings': warnings, 'plots': {},
                'missing_group_period_returns': [int((~np.isfinite(returns[:, g])).sum()) for g in range(5)],
                'missing_long_short_period_returns': int((~np.isfinite(long_short_returns)).sum()),
                'first_signal_date': frame.iloc[0]['signal_date'] if n else None,
                'last_signal_date': frame.iloc[-1]['signal_date'] if n else None,
                'first_entry_date': frame.iloc[0]['entry_date'] if n else None,
                'last_exit_date': frame.iloc[-1]['exit_date'] if n else None}
        if make_plots:
            try:
                meta['plots'] = _plot_factor(name, frame, meta, folder, horizon,
                                              bool(n and np.isfinite(opens[signals[0] + 1])))
            except ImportError as error:
                warnings.append(f'PNG plots unavailable ({error}); install requirements-plot.txt. CSV export remains available.')
        manifest['factors'][name] = meta
        manifest['warnings'].extend(f'{name}: {message}' for message in warnings)
    manifest['n_factors'] = len(manifest['factors'])
    columns = (['factor', 'period', 'signal_date', 'entry_date', 'exit_date'] +
               [item for group in _GROUPS for item in (group + '_return', group + '_nav')] +
               ['long_short_return', 'long_short_nav',
                'csi500_return', 'csi500_nav', 'csi500_matched_return', 'csi500_matched_nav',
                'equal_weight_universe_return', 'equal_weight_universe_nav'])
    wide = pd.concat(wide_frames, ignore_index=True) if wide_frames else pd.DataFrame(columns=columns)
    long = pd.DataFrame(long_rows, columns=['factor', 'group', 'period', 'signal_date', 'entry_date',
                                          'exit_date', 'size', 'return', 'nav', 'cash_slots', 'stale_slots'])
    curve_columns = (['factor', 'period', 'signal_date', 'entry_date', 'exit_date'] +
                     [group + '_nav' for group in _GROUPS] +
                     ['long_short_nav', 'csi500_nav', 'csi500_matched_nav', 'equal_weight_universe_nav'])
    for key, filename, data in (
        ('period_returns', 'backtest_period_returns.csv', wide),
        ('group_period_returns', 'backtest_group_period_returns.csv', long),
        ('curve_data', 'backtest_curve_data.csv', wide[curve_columns]),
    ):
        path = output / filename
        _atomic_text(path, '\ufeff' + data.to_csv(index=False, na_rep=''))
        manifest['files'][key] = str(path)
    gallery = folder / 'index.html'
    _atomic_text(gallery, _gallery(manifest['factors']))
    manifest['files']['gallery'] = str(gallery)
    path = output / 'backtest_curve_manifest.json'
    manifest['files']['manifest'] = str(path)
    _atomic_text(path, json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False))
    return manifest
