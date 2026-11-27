# coding=utf-8
"""
Step3：读取Step2原始缓存 → 行业/市值中性化 → 中性化五日IC

修正：IC计算改为逐日对齐排名，确保因子和收益在同一股票集合上排名
"""
import sys, os, time, warnings, json
from pathlib import Path
import hashlib
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
from config.settings import DATA_PROCESSED, DATA_RAW, OUTPUT, PREDICTION_HORIZONS
from src.data.panel_utils import build_forward_returns, daily_rank_ic, evaluation_masks
from src.execution import ComputingBackend, backend_arguments
from src.data.result_store import ResultStore
from src.data.run_resume import run_signature, load_resume
from src.data.neutral_cache import NeutralFactorCache
from src.data.raw_cache import open_raw_cache

from src.factors.alpha_001_050 import *
from src.factors.alpha_051_100 import *
from src.factors.alpha_101_150 import *
from src.factors.alpha_151_191 import *


def get_all_alpha_funcs():
    funcs = {}
    for name in sorted(globals().keys()):
        if name.startswith('alpha') and callable(globals()[name]):
            funcs[name] = globals()[name]
    return funcs


def load_industry_mapping(stocks):
    """加载申万一级行业分类"""
    raw_path = DATA_RAW / "申万一级行业分类_最新版.csv"
    ind_df = pd.read_csv(raw_path, encoding='utf-8')

    code_col = ind_df.columns[0]
    name_col = ind_df.columns[2]

    ind_df = ind_df[[code_col, name_col]].copy()
    ind_df.columns = ['ts_code', 'industry']
    ind_df = ind_df.drop_duplicates(subset='ts_code')

    ind_codes = pd.Categorical(ind_df['industry']).codes
    ind_map = dict(zip(ind_df['ts_code'], ind_codes))

    industry = np.full(len(stocks), -1, dtype=np.int32)
    for i, s in enumerate(stocks):
        if s in ind_map:
            industry[i] = ind_map[s]

    n_ind = max(ind_codes.max() + 1, 1)
    return industry, n_ind


def build_dummy_matrix(industry, n_ind):
    """构建行业哑变量矩阵 N×(n_ind-1)"""
    N = len(industry)
    dummies = np.zeros((N, n_ind - 1), dtype=np.float64)
    for k in range(1, n_ind):
        dummies[:, k - 1] = (industry == k).astype(np.float64)
    return dummies


def neutralize_factor(factor, dummies, log_mv):
    """逐日截面OLS回归取残差"""
    T, N = factor.shape
    residual = np.full_like(factor, np.nan)

    for t in range(T):
        f = factor[t]
        mv = log_mv[t]
        mask = np.isfinite(f) & np.isfinite(mv) & np.isfinite(dummies).all(axis=1)
        nv = mask.sum()
        if nv < 50:
            continue

        f_v = f[mask]
        mv_v = mv[mask]
        D_v = dummies[mask]

        X = np.column_stack([D_v, mv_v, np.ones(nv)])
        try:
            beta = np.linalg.lstsq(X, f_v, rcond=None)[0]
            pred = X @ beta
            residual[t, mask] = f_v - pred
        except np.linalg.LinAlgError as exc:
            raise RuntimeError(f'中性化求解失败：日期行{t}，有效股票{nv}') from exc

    return residual


def correct_rank_ic(factor, fwd_ret):
    """兼容返回有效日序列；共同有限样本和并列平均排名由统一工具处理。"""
    ic = daily_rank_ic(factor, fwd_ret)
    return ic[np.isfinite(ic)]


def correct_rank_ic_segmented(factor, fwd_ret, seg_masks):
    """分段IC计算，返回每段IC统计"""
    results = {}
    segments = seg_masks.items() if hasattr(seg_masks, 'items') else seg_masks
    for seg_name, seg_mask in segments:
        seg_f = factor[seg_mask]
        seg_r = fwd_ret[seg_mask]
        ic_arr = correct_rank_ic(seg_f, seg_r)
        results[seg_name] = compute_ic_stats(ic_arr)
    return results


def compute_ic_stats(ic_arr):
    if len(ic_arr) < 10:
        return {'ic_mean': 0, 'ic_std': 0, 'ic_ir': 0, 't_value': 0, 'win_rate': 0, 'n': 0}
    ic_mean = ic_arr.mean()
    ic_std = ic_arr.std()
    ic_ir = ic_mean / ic_std if ic_std > 0 else 0
    t_val = ic_mean / (ic_std / np.sqrt(len(ic_arr))) if ic_std > 0 and len(ic_arr) > 1 else 0
    win_rate = (ic_arr > 0).mean() if ic_mean > 0 else (ic_arr < 0).mean()
    return {
        'ic_mean': float(ic_mean),
        'ic_std': float(ic_std),
        'ic_ir': float(ic_ir),
        't_value': float(t_val),
        'win_rate': float(win_rate),
        'n': int(len(ic_arr)),
    }


def main():
    args = backend_arguments('Step3：读取原始缓存做行业/市值中性化及五日/十日IC')
    backend = ComputingBackend(args.backend, args.device)
    output = Path(args.output_dir).expanduser().resolve() if getattr(args, 'output_dir', None) else OUTPUT
    funcs = get_all_alpha_funcs()
    horizons = tuple(PREDICTION_HORIZONS)
    raw_cache = open_raw_cache(DATA_PROCESSED, funcs, horizons)
    extra_inputs = (DATA_RAW / '申万一级行业分类_最新版.csv',)
    metadata = run_signature('step3', DATA_PROCESSED, horizons, backend, funcs, extra_inputs, raw_cache_fingerprint=raw_cache.metadata['fingerprint'])
    resume = getattr(args, 'resume', None)
    # Old summary-only checkpoints cannot bypass the matrix/IC cache checks.
    load_resume(resume, metadata, funcs)
    metadata.update(factor_representation='industry_size_ols_residual',
                    resumed_from=str(resume) if resume else None)
    store = ResultStore(output, 'step3', metadata)
    dates = np.load(DATA_PROCESSED / 'dates.npy', allow_pickle=True)
    stocks = np.load(DATA_PROCESSED / 'stocks.npy', allow_pickle=True)
    shape = (len(dates), len(stocks))
    cache = NeutralFactorCache(DATA_PROCESSED, metadata, shape, horizons)
    print('计算后端: ' + json.dumps(backend.describe(), ensure_ascii=False), flush=True)
    print('流程: 读取Step2原始缓存 → 行业/流通市值OLS残差 → 五日、十日Rank IC', flush=True)
    print(f'本地缓存: {cache.path}', flush=True)
    print(f'T={shape[0]}, N={shape[1]}；中性化使用CPU；兼容缓存自动复用。', flush=True)
    seg_masks = evaluation_masks(dates)
    data = fwd_rets = dummies = log_mv = None
    results = {}
    n_ok = n_fail = n_cached = 0
    started = time.time()

    def summarize(ic):
        stats = {}
        for column, h in enumerate(horizons):
            for segment, mask in seg_masks.items():
                values = ic[mask, column]
                stats[f'{segment}_h{h}'] = compute_ic_stats(values[np.isfinite(values)])
        return stats

    for index, (name, func) in enumerate(funcs.items(), 1):
        began = time.time()
        cached = cache.load(name)
        if cached is not None:
            status, error = cached['status'], cached.get('error')
            stats = summarize(cached['ic']) if status == 'ok' else {}
            n_cached += 1
        else:
            # Lazy load: repeating a completed run only reads the checked cache.
            if data is None:
                print('加载面板、真实报价收益与中性化输入...', flush=True)
                with np.load(DATA_PROCESSED / 'panel.npz') as panel:
                    data = {key: panel[key] for key in ('quote_open', 'quote_close', 'quote_valid', 'ipo_eligible', 'panel_schema_version', 'circ_mv')}
                if data['quote_open'].shape != shape:
                    raise ValueError('股票/日期轴与面板形状不一致，请重新运行Step1。')
                industry, n_ind = load_industry_mapping(stocks)
                dummies = build_dummy_matrix(industry, n_ind)
                with np.errstate(divide='ignore', invalid='ignore'):
                    log_mv = np.where(data['circ_mv'] > 0, np.log(data['circ_mv']), np.nan)
                fwd_rets = {h: build_forward_returns(data, h, dates=dates) for h in horizons}
                current = run_signature('step3', DATA_PROCESSED, horizons, backend, funcs, extra_inputs, raw_cache_fingerprint=raw_cache.metadata['fingerprint'])
                if current['fingerprint'] != metadata['fingerprint']:
                    raise RuntimeError('面板、行业文件或代码在加载期间变化，请停止其他写入后重新运行。')
            status, error, fatal_error = 'ok', None, None
            neutral = ic = None
            stats = {}
            try:
                source = raw_cache.load(name)
                if source is None:
                    raise ValueError(f'原始缓存缺少已提交因子: {name}')
                raw = raw_cache.load_factor(name) if source['status'] == 'ok' else None
                if raw is None or raw.shape != shape or not np.isfinite(raw).any():
                    status, error = 'invalid', source.get('error') or '原始因子没有有限值'
                else:
                    neutral = neutralize_factor(raw, dummies, log_mv)
                    if not np.isfinite(neutral).any():
                        status, error = 'invalid', '中性化后没有有效截面'
                        neutral = None
                    else:
                        ic = np.column_stack([
                            backend.daily_rank_ic(neutral, fwd_rets[h]) for h in horizons
                        ])
                        stats = summarize(ic)
                del raw
            except Exception as exc:
                status, error = 'error', f'{type(exc).__name__}: {exc}'
                raw = None
                neutral = ic = None
                if backend.name == 'cuda':
                    fatal_error = exc
            # Write failures must stop the run, never masquerade as a factor error.
            cache.save(name, neutral, ic, status=status, error=error)
            del neutral, ic
            store.save_factor(name, stats, status=status, error=error)
            if fatal_error is not None:
                raise fatal_error
        results[name] = stats
        n_ok += status == 'ok'
        n_fail += status != 'ok'
        if cached is not None:
            store.save_factor(name, stats, status=status, error=error)
        if status != 'ok':
            print(f'  {name}: {status} {error}', flush=True)
        if index % 5 == 0 or time.time() - began > 10 or index == len(funcs):
            print(f'  [{index}/{len(funcs)}] {name} {time.time()-began:.1f}s '
                  f'ok={n_ok}, fail={n_fail}, cache={n_cached}, '
                  f'elapsed={time.time()-started:.0f}s', flush=True)

    # Recheck provenance before publishing a batch for stock selection.
    if run_signature('step3', DATA_PROCESSED, horizons, backend, funcs, extra_inputs, raw_cache_fingerprint=raw_cache.metadata['fingerprint'])['fingerprint'] != metadata['fingerprint']:
        raise RuntimeError('计算期间输入或代码发生变化，本批缓存未发布。请重新运行。')
    cache.finalize(dates)
    rows = []
    for name, segments in results.items():
        row = {'factor': name, 'factor_representation': 'industry_size_ols_residual'}
        for segment in seg_masks:
            for h in horizons:
                stats = segments.get(f'{segment}_h{h}', {})
                for suffix, field in [('ic', 'ic_mean'), ('ir', 'ic_ir'), ('t', 't_value'),
                                      ('win', 'win_rate'), ('n', 'n')]:
                    row[f'{segment}_h{h}_{suffix}'] = stats.get(field, 0)
        rows.append(row)
    saved = store.finalize(results, pd.DataFrame(rows), backend.describe(),
                           'ic_results_neutralized.json', 'factor_summary_neutralized.csv')
    print(f'完成: ok={n_ok}, fail={n_fail}, 缓存复用={n_cached}, 耗时={time.time()-started:.0f}s', flush=True)
    for h in horizons:
        key = f'full_h{h}'
        print(f'\n中性化后{h}日IC（全期，按|平均IC|前20）:', flush=True)
        ranked = sorted(results, key=lambda name: abs(results[name].get(key, {}).get('ic_mean', 0)), reverse=True)
        for name in ranked[:20]:
            print(f"  {name}: {results[name].get(key, {}).get('ic_mean', 0):+.4f}", flush=True)
    print(f"IC结果: {saved['json']}", flush=True)
    print(f"汇总表: {saved['csv']}", flush=True)
    print(f'IC与中性化因子缓存: {cache.path}', flush=True)
    return cache


if __name__ == '__main__':
    main()
