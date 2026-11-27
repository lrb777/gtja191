# coding=utf-8
"""全市场等人数五分组研究回测；每5个交易日换仓，组内等权。

按信号日有资格且中性化因子有限的全体股票排序，分为Q1-Q5，人数最多相差1。
Q5始终对应预期较好的信号，多空为Q5-Q1；沿用五日归档的20因子名单。
期内停止更新按最后有效收盘价估值、期末结算，停更期间不参与新选股。
"""
import sys, os, time, warnings, json
from pathlib import Path
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
from config.settings import DATA_PROCESSED, DATA_RAW, OUTPUT
from src.data.panel_utils import evaluation_masks, signal_eligibility
from src.data.neutral_cache import open_neutral_cache
from src.data.backtest_returns import (build_settlement_returns, SETTLEMENT_POLICY,
                                      SETTLEMENT_ASSUMPTIONS)
from src.data.backtest_reporting import export_backtest_curves
from src.factors.alpha_001_050 import *
from src.factors.alpha_051_100 import *
from src.factors.alpha_101_150 import *
from src.factors.alpha_151_191 import *


SELECTED_FACTORS = [
    'alpha42', 'alpha46', 'alpha62', 'alpha83', 'alpha99',
    'alpha34', 'alpha61', 'alpha16', 'alpha41', 'alpha90',
    'alpha132', 'alpha88', 'alpha71', 'alpha100', 'alpha190',
    'alpha97', 'alpha159', 'alpha95', 'alpha150', 'alpha70',
]

POSITIVE_IC = [
    'alpha42', 'alpha46', 'alpha62', 'alpha83', 'alpha99',
    'alpha34', 'alpha61', 'alpha16', 'alpha41', 'alpha90',
]

REBALANCE_DAYS = 5
N_GROUPS = 5
GROUPING_POLICY = 'signal_sorted_equal_count_v1'
GROUPING_ASSUMPTIONS = {
    'universe': '每个信号日有选股资格且当前因子值有限的全部股票，不固定截取5000只。',
    'balance': '按排序后的股票位置等分，每只股票恰好属于一组，最大与最小组人数至多相差1。',
    'direction': '正IC按因子升序、负IC按因子降序，Q5始终是预期较好的一组，多空Q5-Q1。',
    'ties': '因子并列按面板固定列顺序稳定排序；当前面板列按股票代码排序，允许跨组拆分并列值。',
    'weights': '每组独立等权；买入无报价的原权重留现金，不剔除后重新归一。',
    'selection': '分组只依赖信号日资格和因子，不使用未来收益或未来报价覆盖率。',
}


def get_alpha_func(name):
    return globals()[name]


def get_all_alpha_funcs():
    return {name: value for name, value in sorted(globals().items())
            if name.startswith('alpha') and callable(value)}


def factor_selection_details():
    """Attach the frozen historical ranking only when it matches this run."""
    path = Path(__file__).resolve().parents[1] / 'config' / 'backtest_selection_h10.json'
    if path.exists():
        snapshot = json.loads(path.read_text(encoding='utf-8'))
        if (snapshot.get('selected_factors') == SELECTED_FACTORS
                and snapshot.get('positive_ic') == POSITIVE_IC
                and snapshot.get('holding_period_days') == REBALANCE_DAYS):
            return snapshot
    return {'mode': 'fixed_list', 'automatic_reselection': False,
            'source': 'SELECTED_FACTORS / POSITIVE_IC',
            'note': '当前自定义列表未匹配历史IC筛选快照。'}


def split_signal_groups(factor_row, eligible_row, n_groups, positive=True):
    """Partition all eligible finite signals into balanced, disjoint groups."""
    if (isinstance(n_groups, (bool, np.bool_))
            or not isinstance(n_groups, (int, np.integer)) or n_groups < 1):
        raise ValueError('分组数必须为正整数。')
    values = np.asarray(factor_row, dtype=np.float64)
    eligible = np.asarray(eligible_row)
    if values.ndim != 1 or eligible.shape != values.shape or eligible.dtype != np.bool_:
        raise ValueError('因子截面与选股资格必须是同形的一维数组，资格为布尔值。')
    indices = np.flatnonzero(np.isfinite(values) & eligible)
    if len(indices) < n_groups:
        return []
    scores = values[indices] if positive else -values[indices]
    order = np.argsort(scores, kind='stable')
    return list(np.array_split(indices[order], n_groups))


def compute_group_returns(factor, ret, rebalance_indices, n_groups, signal_eligible,
                          positive=True, return_diagnostics=False,
                          settlement_details=None):
    """Equal-count signal groups; unresolved member returns still invalidate a group."""
    if (isinstance(n_groups, (bool, np.bool_))
            or not isinstance(n_groups, (int, np.integer)) or n_groups < 1):
        raise ValueError('分组数必须为正整数。')
    factor, ret = np.asarray(factor), np.asarray(ret)
    signal_eligible = np.asarray(signal_eligible)
    if (factor.ndim != 2 or ret.shape != factor.shape
            or signal_eligible.shape != factor.shape or signal_eligible.dtype != np.bool_):
        raise ValueError('因子、收益和布尔选股资格必须为同形二维数组。')
    if settlement_details is not None:
        for field in ('entry_unavailable', 'stale_exit'):
            values = np.asarray(settlement_details[field])
            if values.shape != factor.shape or values.dtype != np.bool_:
                raise ValueError(f'结算诊断 {field} 必须是与因子同形的布尔数组。')

    group_rets = np.full((len(rebalance_indices), n_groups), np.nan)
    diagnostics = {
        'n_groups': int(n_groups),
        'rebalance_indices': [int(t) for t in rebalance_indices],
        'valid_signal_count': [], 'group_missing_returns': [], 'group_sizes': [],
        'insufficient_signal': [], 'constant_signal': [], 'tied_boundary_count': [],
        'group_cash_entries': [], 'group_stale_settlements': [],
        'definitions': {
            'groups_not_formed': '有效股票少于分组数时不分组，人数记0、收益及事件数为空。',
            'group_sizes': '信号日实际分组人数；可分组时所有有效股票恰好分入一组，组间最多差1只。',
            'missing_returns': '应用研究结算规则后仍非有限的组员收益数；不删除成员或补位。',
            'constant_signal': '有效因子全并列时仍稳定等人数分组，并标记缺乏截面区分。',
            'tied_boundary_count': '相邻组边界两只股票因子值相同的边界数。',
            'cash_entries': '买入端无有效报价的原权重留现金、收益0，不补位。',
            'stale_settlements': '已买入后期末无有效报价，按期间最后有效收盘价结算的数量。',
        },
    }
    for i, t in enumerate(rebalance_indices):
        f, r = factor[t], ret[t]
        valid = np.isfinite(f) & signal_eligible[t]
        nv = int(valid.sum())
        insufficient = nv < n_groups
        diagnostics['valid_signal_count'].append(nv)
        diagnostics['group_missing_returns'].append([None] * n_groups)
        diagnostics['group_sizes'].append([0] * n_groups)
        diagnostics['insufficient_signal'].append(insufficient)
        diagnostics['constant_signal'].append(bool(nv > 0 and np.max(f[valid]) == np.min(f[valid])))
        diagnostics['tied_boundary_count'].append(None)
        diagnostics['group_cash_entries'].append([None] * n_groups)
        diagnostics['group_stale_settlements'].append([None] * n_groups)
        if insufficient:
            continue
        groups = split_signal_groups(f, signal_eligible[t], n_groups, positive)
        diagnostics['tied_boundary_count'][i] = sum(
            bool(f[left[-1]] == f[right[0]]) for left, right in zip(groups, groups[1:]))
        for g, indices in enumerate(groups):
            missing = int((~np.isfinite(r[indices])).sum())
            diagnostics['group_sizes'][i][g] = int(len(indices))
            diagnostics['group_missing_returns'][i][g] = missing
            if settlement_details is not None:
                diagnostics['group_cash_entries'][i][g] = int(
                    settlement_details['entry_unavailable'][t, indices].sum())
                diagnostics['group_stale_settlements'][i][g] = int(
                    settlement_details['stale_exit'][t, indices].sum())
            if missing == 0:
                group_rets[i, g] = np.mean(r[indices])
    return (group_rets, diagnostics) if return_diagnostics else group_rets


def summarize_missing_diagnostics(diagnostics):
    """Aggregate group diagnostics; event categories may overlap."""
    n_groups = diagnostics['n_groups']
    group_counts = diagnostics['group_missing_returns']
    summary = {
        'insufficient_signal_periods': sum(diagnostics['insufficient_signal']),
        'constant_signal_periods': sum(diagnostics['constant_signal']),
        'group_empty_periods': [
            sum(not insufficient and sizes[g] == 0 for insufficient, sizes in
                zip(diagnostics['insufficient_signal'], diagnostics['group_sizes']))
            for g in range(n_groups)],
        'group_missing_return_periods': [
            sum(row[g] is not None and row[g] > 0 for row in group_counts)
            for g in range(n_groups)],
        'group_missing_return_holdings': [
            sum(row[g] for row in group_counts if row[g] is not None)
            for g in range(n_groups)],
        'tied_boundary_periods': sum(
            n is not None and n > 0 for n in diagnostics['tied_boundary_count']),
        'counts_can_overlap': True,
    }
    for source, target in [('cash_entries', 'cash_entry'),
                           ('stale_settlements', 'stale_settlement')]:
        groups = diagnostics[f'group_{source}']
        summary[f'group_{target}_periods'] = [
            sum(row[g] is not None and row[g] > 0 for row in groups)
            for g in range(n_groups)]
        summary[f'group_{target}_slots'] = [
            sum(row[g] for row in groups if row[g] is not None)
            for g in range(n_groups)]
    return summary


def group_monotonicity(group_annual_returns):
    """Q1至Q5年化收益必须严格递增；相等或反转均不通过。"""
    if any(value is None or not np.isfinite(value) for value in group_annual_returns):
        return None
    return all(left < right for left, right
               in zip(group_annual_returns, group_annual_returns[1:]))


def compute_stats(returns):
    """缺失任一期时不拼接净值或年化，只保留已观测期胜率和计数。"""
    returns = np.asarray(returns, dtype=float)
    observed = np.isfinite(returns)
    n_observed = int(observed.sum())
    n_missing = int((~observed).sum())
    observed_win_rate = float((returns[observed] > 0).mean()) if n_observed else None
    result = {
        'total_return': None, 'ann_return': None, 'ann_vol': None,
        'sharpe': None, 'max_drawdown': None, 'win_rate': None,
        'observed_win_rate': observed_win_rate,
        'n_periods': int(len(returns)), 'n_observed_periods': n_observed,
        'missing_periods': n_missing,
        'performance_status': 'incomplete_periods' if n_missing else 'insufficient_periods',
    }
    if n_missing or n_observed < 10:
        return result
    rets = returns

    cum = np.cumprod(1 + rets)
    total_ret = cum[-1] - 1
    n_years = len(rets) * REBALANCE_DAYS / 244
    if n_years <= 0:
        return result
    ann_ret = (1 + total_ret) ** (1 / n_years) - 1

    ann_vol = rets.std() * np.sqrt(244 / REBALANCE_DAYS)
    sharpe = ann_ret / ann_vol if ann_vol > 0 else 0

    # 首期亏损也从初始资本1计算回撤；输出净值曲线仍保持原有期数。
    peak = np.maximum.accumulate(np.r_[1.0, cum])[1:]
    dd = (cum - peak) / peak
    max_dd = dd.min()

    win_rate = (rets > 0).mean()

    result.update({
        'total_return': float(total_ret),
        'ann_return': float(ann_ret),
        'ann_vol': float(ann_vol),
        'sharpe': float(sharpe),
        'max_drawdown': float(max_dd),
        'win_rate': float(win_rate),
        'performance_status': 'ok',
    })
    return result


def format_metric(value, percentage=False, signed=False):
    """缺失绩效在控制台明确标为不可评估。"""
    if value is None or not np.isfinite(value):
        return '不可评估'
    return format(value, ('+' if signed else '') + ('.2%' if percentage else '.2f'))


def cumulative_returns(returns):
    """Preserve period count; incomplete series never becomes a stitched curve."""
    return [float(x) for x in np.cumprod(1 + returns)] if np.isfinite(returns).all() else None


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    print('=' * 70)
    print('Step4: 全市场等人数五分组回测 + 单调性检验')
    print('=' * 70)
    selection_details = factor_selection_details()
    cache = open_neutral_cache(DATA_PROCESSED, DATA_RAW, get_all_alpha_funcs())
    factor_cache = {'path': str(cache.path),
                    'fingerprint': cache.metadata['fingerprint']}
    print(f'因子来源: 行业、市值中性化缓存 {cache.path}', flush=True)
    print(f'固定持有及调仓周期: {REBALANCE_DAYS}个交易日；未扣交易费用。', flush=True)
    print('加载面板数据...', flush=True)
    with np.load(DATA_PROCESSED / 'panel.npz') as panel:
        data = {k: panel[k] for k in panel.files}
    dates = np.load(DATA_PROCESSED / 'dates.npy', allow_pickle=True)
    T, N = data['close'].shape
    print(f'  T={T}, N={N}', flush=True)
    fwd_ret, settlement_details = build_settlement_returns(data, REBALANCE_DAYS, dates=dates)
    signal_eligible = signal_eligibility(data)
    bt_indices = np.flatnonzero(evaluation_masks(dates)['2021-2026'])
    if not len(bt_indices):
        raise ValueError('配置的评估区间内没有2021年及以后的回测交易日。')
    rebalance_indices = list(range(bt_indices[0], bt_indices[-1] - REBALANCE_DAYS + 1,
                                   REBALANCE_DAYS))
    holding_periods = [
        {'period': i + 1, 'signal_date': str(pd.Timestamp(dates[t]).date()),
         'entry_date': str(pd.Timestamp(dates[t + 1]).date()),
         'exit_date': str(pd.Timestamp(dates[t + REBALANCE_DAYS]).date())}
        for i, t in enumerate(rebalance_indices)]
    print(f'  回测区间: {dates[bt_indices[0]]} ~ {dates[bt_indices[-1]]} ({len(bt_indices)}天)', flush=True)
    print(f'  换仓次数: {len(rebalance_indices)}', flush=True)
    print(f'  当期全部合格且因子有效股票按信号排序分{N_GROUPS}组，人数最多差1只，组内等权。', flush=True)
    print('  并列因子按固定股票列顺序稳定拆组；Q5预期较好，多空Q5-Q1。', flush=True)
    print('  期内停更按最后有效收盘价估值、期末结算；停更期间不选，报价恢复后可重新入选。', flush=True)
    print('  买入端无报价原权重留现金，不补位；IC仍使用原有真实端点。', flush=True)
    results = {}
    t_start = time.time()
    for i, name in enumerate(SELECTED_FACTORS):
        t0 = time.time()
        positive = name in POSITIVE_IC
        print(f"\n[{i+1}/{len(SELECTED_FACTORS)}] {name} (IC {'正' if positive else '负'})...", flush=True)
        try:
            factor = cache.load_factor(name)
            if factor.shape != (T, N) or not np.isfinite(factor).any():
                print('  跳过: 因子无效', flush=True)
                results[name] = {}
                continue
            group_rets, diagnostics = compute_group_returns(
                factor, fwd_ret, rebalance_indices, N_GROUPS, signal_eligible,
                positive, return_diagnostics=True, settlement_details=settlement_details)
            diagnostics['rebalance_dates'] = [str(pd.Timestamp(dates[t]).date()) for t in rebalance_indices]
            summary = summarize_missing_diagnostics(diagnostics)
            group_stats = [compute_stats(group_rets[:, g]) for g in range(N_GROUPS)]
            size_stats = []
            for g in range(N_GROUPS):
                sizes = [row[g] for row in diagnostics['group_sizes']]
                size_stats.append({'min': int(min(sizes)) if sizes else None,
                                   'mean': float(np.mean(sizes)) if sizes else None,
                                   'max': int(max(sizes)) if sizes else None})
            long_short = group_rets[:, -1] - group_rets[:, 0]
            ls_stats = compute_stats(long_short)
            missing_periods = {
                'groups': [int((~np.isfinite(group_rets[:, g])).sum()) for g in range(N_GROUPS)],
                'long_short': int((~np.isfinite(long_short)).sum()),
            }
            group_annual_returns = [s['ann_return'] for s in group_stats]
            all_constant = bool(rebalance_indices) and summary['constant_signal_periods'] == len(rebalance_indices)
            monotonic = None if all_constant else group_monotonicity(group_annual_returns)
            results[name] = {
                'output_schema_version': 5,
                'holding_period_days': REBALANCE_DAYS,
                'rebalance_days': REBALANCE_DAYS,
                'positive_ic': positive,
                'factor_representation': 'industry_size_ols_residual',
                'factor_cache': factor_cache,
                'statistics_scope': 'full_strategy_unassessable_if_any_period_missing',
                'return_policy': SETTLEMENT_POLICY,
                'return_policy_details': SETTLEMENT_ASSUMPTIONS.copy(),
                'grouping_policy': GROUPING_POLICY,
                'grouping_policy_details': dict(GROUPING_ASSUMPTIONS, n_groups=N_GROUPS),
                'total_periods': len(rebalance_indices),
                'holding_periods': holding_periods,
                'group_period_returns': [[float(x) if np.isfinite(x) else None for x in row]
                                         for row in group_rets],
                'factor_selection': selection_details,
                'missing_periods': missing_periods,
                'missing_diagnostics': diagnostics,
                'missing_diagnostic_summary': summary,
                'group_stats': group_stats,
                'group_size_stats': size_stats,
                'long_short_stats': ls_stats,
                'group_mean_returns': group_annual_returns,
                'monotonic': monotonic,
                'group_cumret': [cumulative_returns(group_rets[:, g]) for g in range(N_GROUPS)],
                'long_short_cumret': cumulative_returns(long_short),
            }
            print(f"  信号不足={summary['insufficient_signal_periods']}期，因子全并列={summary['constant_signal_periods']}期", flush=True)
            print(f"  缺失期: 各组={missing_periods['groups']}，多空={missing_periods['long_short']}", flush=True)
            print(f"  买入无报价现金槽位: 各组累计={summary['group_cash_entry_slots']}", flush=True)
            print(f"  末价估值结算持仓: 各组累计={summary['group_stale_settlement_slots']}", flush=True)
            for g, stats in enumerate(group_stats):
                count = size_stats[g]
                mean_size = f"{count['mean']:.1f}" if count['mean'] is not None else '-'
                print(f"  Q{g+1}: 股票数(最小/均值/最大)={count['min']}/{mean_size}/{count['max']} "
                      f"年化={format_metric(stats['ann_return'], True, True)} "
                      f"夏普={format_metric(stats['sharpe'])} "
                      f"回撤={format_metric(stats['max_drawdown'], True)} "
                      f"观测期胜率={format_metric(stats['observed_win_rate'], True)}", flush=True)
            print(f"  多空: 年化={format_metric(ls_stats['ann_return'], True, True)} "
                  f"夏普={format_metric(ls_stats['sharpe'])} "
                  f"单调性={'不可评估' if monotonic is None else ('✓' if monotonic else '✗')}", flush=True)
        except Exception as e:
            print(f'  ERROR: {e}', flush=True)
            results[name] = {}
        elapsed = time.time() - t_start
        print(f'  耗时: {time.time()-t0:.1f}s, 总进度: {i+1}/{len(SELECTED_FACTORS)}, '
              f'ETA: {elapsed/(i+1)*len(SELECTED_FACTORS):.0f}s', flush=True)

    print(f"\n全部完成! 总耗时: {time.time()-t_start:.0f}s", flush=True)
    outpath = OUTPUT / 'backtest_results.json'
    with open(outpath, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f'结果已保存: {outpath}', flush=True)
    print('\n=== 汇总：全市场五分组年化收益 ===')
    print('因子 | 方向 | ' + ' | '.join(f'Q{g+1}' for g in range(N_GROUPS)) + ' | 多空年化 | 多空夏普 | 单调性')
    rows = []
    for name in SELECTED_FACTORS:
        r = results.get(name, {})
        if not r:
            rows.append({'factor': name})
            continue
        direction = '因子升序' if r['positive_ic'] else '因子降序'
        ls = r['long_short_stats']
        mono = '不可评估' if r['monotonic'] is None else ('✓' if r['monotonic'] else '✗')
        print(f'{name} | {direction} | ' + ' | '.join(
            format_metric(s['ann_return'], True, True) for s in r['group_stats']) +
            f" | {format_metric(ls['ann_return'], True, True)} | {format_metric(ls['sharpe'])} | {mono}")
        diag = r['missing_diagnostic_summary']
        row = {
            'factor': name, 'direction': direction, 'n_groups': N_GROUPS,
            'holding_period_days': REBALANCE_DAYS, 'rebalance_days': REBALANCE_DAYS,
            'return_policy': r['return_policy'], 'grouping_policy': r['grouping_policy'],
            'total_periods': r['total_periods'],
            'insufficient_signal_periods': diag['insufficient_signal_periods'],
            'constant_signal_periods': diag['constant_signal_periods'],
            'long_short_ann_return': ls['ann_return'], 'long_short_sharpe': ls['sharpe'],
            'long_short_max_dd': ls['max_drawdown'], 'long_short_win_rate': ls['win_rate'],
            'long_short_observed_win_rate': ls['observed_win_rate'],
            'long_short_missing_periods': r['missing_periods']['long_short'],
            'monotonic': r['monotonic'],
        }
        for g, stats in enumerate(r['group_stats']):
            q = f'Q{g+1}_'
            for target, source in [('ann_return', 'ann_return'), ('sharpe', 'sharpe'),
                                   ('max_dd', 'max_drawdown'), ('win_rate', 'win_rate'),
                                   ('observed_win_rate', 'observed_win_rate'),
                                   ('observed_periods', 'n_observed_periods'),
                                   ('missing_periods', 'missing_periods')]:
                row[q + target] = stats[source]
            for key in ('min', 'mean', 'max'):
                row[q + key + '_size'] = r['group_size_stats'][g][key]
            for event in ('cash_entry', 'stale_settlement'):
                for count in ('periods', 'slots'):
                    row[q + event + '_' + count] = diag[f'group_{event}_{count}'][g]
        rows.append(row)
    csv_path = OUTPUT / 'backtest_summary.csv'
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    print(f'汇总已保存: {csv_path}', flush=True)
    has_benchmark = 'benchmark_open' in data and 'benchmark_close' in data
    benchmark_open = (np.asarray(data['benchmark_open'])[:, 0] if has_benchmark
                      else np.full(T, np.nan))
    benchmark_close = (np.asarray(data['benchmark_close'])[:, 0] if has_benchmark
                       else np.full(T, np.nan))
    if not has_benchmark:
        print('  面板缺少中证500报价：保存周期收益，跳过对比绘图；缺失基准保持为空。', flush=True)
    # 成果先保存；绘图失败不会使已计算的分组结果丢失。
    try:
        report = export_backtest_curves(
            results, dates, benchmark_open, benchmark_close, OUTPUT,
            horizon=REBALANCE_DAYS, make_plots=has_benchmark)
        print(f"逐期收益及曲线数据已保存: {OUTPUT}", flush=True)
        if has_benchmark:
            print(f"五组与中证500对比图: {OUTPUT / 'backtest_curves' / 'index.html'}", flush=True)
    except Exception as exc:
        print(f'  曲线导出失败（回测结果已保存）: {exc}', flush=True)
        raise


if __name__ == '__main__':
    main()
