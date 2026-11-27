# coding=utf-8
"""Step2: cache raw factors, raw 5-day IC and daily sample coverage."""
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from config.settings import DATA_PROCESSED, DATA_RAW, OUTPUT, PREDICTION_HORIZONS
from src.execution import ComputingBackend, backend_arguments
from src.factors.registry import get_all_alpha_funcs
from src.data.ic_reporting import compute_ic_stats, summarize_ic, summary_frame
from src.data.panel_utils import build_forward_returns, evaluation_masks, signal_eligibility
from src.data.raw_cache import RawFactorCache
from src.data.result_store import ResultStore
from src.data.run_resume import run_signature, load_resume


def raw_coverage(factor, eligible, forward_returns, horizons):
    finite = np.isfinite(factor)
    return np.column_stack([
        finite.sum(axis=1), np.isnan(factor).sum(axis=1),
        np.isposinf(factor).sum(axis=1), np.isneginf(factor).sum(axis=1),
        (finite & eligible).sum(axis=1),
        *[(finite & np.isfinite(forward_returns[h])).sum(axis=1) for h in horizons],
    ]).astype(np.int32)


def main():
    args = backend_arguments('Step2：原始因子值、原始五日IC及逐日覆盖统计')
    backend = ComputingBackend(args.backend, args.device)
    output = Path(args.output_dir).expanduser().resolve() if getattr(args, 'output_dir', None) else OUTPUT
    funcs = get_all_alpha_funcs()
    horizons = tuple(PREDICTION_HORIZONS)
    metadata = run_signature('step2', DATA_PROCESSED, horizons, backend, funcs)
    resume = getattr(args, 'resume', None)
    load_resume(resume, metadata, funcs)
    metadata.update(factor_representation='raw_factor', resumed_from=str(resume) if resume else None)
    store = ResultStore(output, 'step2', metadata)
    dates = np.load(DATA_PROCESSED / 'dates.npy', allow_pickle=True)
    stocks = np.load(DATA_PROCESSED / 'stocks.npy', allow_pickle=True)
    shape = (len(dates), len(stocks))
    cache = RawFactorCache(DATA_PROCESSED, metadata, shape, horizons)
    masks = evaluation_masks(dates)
    print('原始因子与原始IC；本步骤不做中性化。', flush=True)
    print('计算后端: ' + json.dumps(backend.describe(), ensure_ascii=False), flush=True)
    print(f'原始缓存: {cache.path}', flush=True)
    print('原始矩阵保留NaN/Inf供诊断；IC只使用共同有限样本。', flush=True)
    data = returns = eligible = None
    results = {}
    n_ok = n_fail = n_cached = 0
    started = time.time()
    for index, (name, func) in enumerate(funcs.items(), 1):
        cached = cache.load(name)
        if cached is not None:
            status, error = cached['status'], cached.get('error')
            ic, coverage = cached['ic'], cached.get('coverage')
            n_cached += 1
        else:
            if data is None:
                print('加载因子输入和真实报价收益...', flush=True)
                with np.load(DATA_PROCESSED / 'panel.npz') as panel:
                    data = {key: panel[key] for key in panel.files}
                if data['close'].shape != shape:
                    raise ValueError('股票/日期轴与面板不一致，请重新运行Step1。')
                returns = {h: build_forward_returns(data, h, dates=dates) for h in horizons}
                eligible = signal_eligibility(data)
                if run_signature('step2', DATA_PROCESSED, horizons, backend, funcs)['fingerprint'] != metadata['fingerprint']:
                    raise RuntimeError('加载期间输入或代码变化，请停止其他写入后重跑。')
            status, error, fatal_error = 'ok', None, None
            raw = ic = coverage = None
            try:
                raw = backend.factor(func, data)
                if raw.shape != shape:
                    status, error, raw = 'invalid', '原始因子形状错误', None
                else:
                    coverage = raw_coverage(raw, eligible, returns, horizons)
                    if not np.isfinite(raw).any():
                        status, error = 'invalid', '原始因子没有有限值'
                        ic = np.full((shape[0], len(horizons)), np.nan)
                    else:
                        ic = np.column_stack([backend.daily_rank_ic(raw, returns[h]) for h in horizons])
            except Exception as exc:
                status, error = 'error', f'{type(exc).__name__}: {exc}'
                raw = ic = coverage = None
                if backend.name == 'cuda':
                    fatal_error = exc
            cache.save(name, raw, ic, status=status, error=error, coverage=coverage)
            raw = None
            if fatal_error is not None:
                store.save_factor(name, {}, status=status, error=error)
                raise fatal_error
        stats = summarize_ic(ic, horizons, masks) if status == 'ok' and ic is not None else {}
        results[name] = stats
        store.save_factor(name, stats, status=status, error=error)
        n_ok += status == 'ok'
        n_fail += status != 'ok'
        if coverage is not None:
            finite_days = int((coverage[:, 0] > 0).sum())
            valid_ic = [int(np.isfinite(ic[:, column]).sum()) for column in range(len(horizons))]
            print(f'  [{index}/{len(funcs)}] {name}: {status}; '
                  f'原始有值日期={finite_days}/{shape[0]}, 完整覆盖日期={int((coverage[:, 0] == shape[1]).sum())}, '
                  f'有效IC日数{horizons}={valid_ic}', flush=True)
        else:
            print(f'  [{index}/{len(funcs)}] {name}: {status} {error}', flush=True)
    if run_signature('step2', DATA_PROCESSED, horizons, backend, funcs)['fingerprint'] != metadata['fingerprint']:
        raise RuntimeError('计算期间输入或代码变化，原始缓存未发布。')
    cache.finalize(dates)
    saved = store.finalize(results, summary_frame(results, horizons, masks, 'raw_factor'),
                           backend.describe(), 'ic_results_raw.json', 'factor_summary_raw.csv')
    print(f'完成: ok={n_ok}, fail={n_fail}, cache={n_cached}, 耗时={time.time()-started:.0f}s', flush=True)
    print(f"原始IC: {saved['csv']}", flush=True)
    print(f'原始值与覆盖统计: {cache.path}', flush=True)
    print('中性化请单独运行 scripts/step3_neutralize_ic.py。', flush=True)
    return cache


if __name__ == '__main__':
    main()
