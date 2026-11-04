# coding=utf-8
"""
Step2: 191因子计算 + 三段两频IC分析（5日、10日）

优化：
1. 从真实报价预计算前瞻收益（所有因子共享）
2. 在因子和收益的共同有限样本上使用并列平均排名
3. 每个频率只算一次IC，再按时间段切分统计（6次→2次）
"""
import sys, os, time, warnings, json
from pathlib import Path
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
from config.settings import DATA_PROCESSED, OUTPUT, PREDICTION_HORIZONS
from src.data.panel_utils import build_forward_returns, daily_rank_ic, evaluation_masks
from src.execution import ComputingBackend, backend_arguments
from src.data.result_store import ResultStore
from src.data.run_resume import run_signature, load_resume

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
    args = backend_arguments('191因子计算与5日/10日IC分析')
    backend = ComputingBackend(args.backend, args.device)
    print('计算后端: ' + json.dumps(backend.describe(), ensure_ascii=False), flush=True)
    output = Path(args.output_dir).expanduser().resolve() if getattr(args, 'output_dir', None) else OUTPUT
    all_funcs = get_all_alpha_funcs()
    metadata = run_signature('step2', DATA_PROCESSED, PREDICTION_HORIZONS, backend, all_funcs)
    resume_path = getattr(args, 'resume', None)
    restored = load_resume(resume_path, metadata, all_funcs)
    metadata['resumed_from'] = str(resume_path) if resume_path else None
    store = ResultStore(output, 'step2', metadata)
    if restored:
        print(f'恢复已完成因子: {len(restored)} 个，跳过重复计算。', flush=True)
    print("加载面板数据...", flush=True)
    panel = np.load(DATA_PROCESSED / "panel.npz")
    dates = np.load(DATA_PROCESSED / "dates.npy", allow_pickle=True)
    T, N = panel["close"].shape
    print(f"  T={T}, N={N}", flush=True)

    data = {k: panel[k] for k in panel.files}
    if run_signature('step2', DATA_PROCESSED, PREDICTION_HORIZONS, backend, all_funcs)['fingerprint'] != metadata['fingerprint']:
        raise RuntimeError('面板在加载期间发生变化，请停止其他写入后重新运行。')
    seg_masks = evaluation_masks(dates)

    horizons = PREDICTION_HORIZONS
    print("预计算真实报价前瞻收益（t+1开盘 -> t+h收盘）...", flush=True)
    fwd_rets = {}
    for h in horizons:
        fwd_rets[h] = build_forward_returns(data, h, dates=dates)
        print(f"  h={h} done", flush=True)

    print("\n计算191因子 + IC...", flush=True)
    print(f"  共 {len(all_funcs)} 个因子", flush=True)

    results = {}
    n_ok = 0
    n_fail = 0
    t_start = time.time()

    for i, (name, func) in enumerate(all_funcs.items()):
        if name in restored:
            record = restored[name]
            results[name] = record['stats']
            n_ok += record['status'] == 'ok'
            n_fail += record['status'] != 'ok'
            store.save_factor(name, record['stats'], status=record['status'], error=record.get('error'))
            continue
        t0 = time.time()
        status, error, fatal_error = 'ok', None, None
        try:
            factor = backend.factor(func, data)
            dt_factor = time.time() - t0

            if factor.shape != (T, N) or np.all(np.isnan(factor)):
                results[name] = {}
                n_fail += 1
                status, error = 'invalid', '因子形状错误或全部为NaN'
                print(f'  SKIP: {name} {error}', flush=True)
            else:
                results[name] = {}
                for h in horizons:
                    ic_arr = backend.daily_rank_ic(factor, fwd_rets[h])
                    for seg_name, seg_mask in seg_masks.items():
                        seg_ic = ic_arr[seg_mask]
                        seg_ic = seg_ic[np.isfinite(seg_ic)]
                        key = f"{seg_name}_h{h}"
                        results[name][key] = compute_ic_stats(seg_ic)
                n_ok += 1
            dt_total = time.time() - t0
            if dt_total > 10:
                print(f"  SLOW: {name} {dt_total:.1f}s (factor={dt_factor:.1f}s)", flush=True)
        except Exception as e:
            results[name] = {}
            n_fail += 1
            status, error = 'error', f'{type(e).__name__}: {e}'
            print(f"  ERROR: {name} {e}", flush=True)
            if backend.name == 'cuda':
                fatal_error = e

        # Persistence failures must escape the factor-computation exception
        # handler: stop now rather than silently losing more completed work.
        store.save_factor(name, results[name], status=status, error=error)
        if fatal_error is not None:
            raise fatal_error

        if (i + 1) % 20 == 0:
            elapsed = time.time() - t_start
            eta = elapsed / (i + 1) * len(all_funcs)
            print(f"  进度: {i+1}/{len(all_funcs)} (ok={n_ok}, fail={n_fail}) elapsed={elapsed:.0f}s eta={eta:.0f}s", flush=True)
        elif (i + 1) % 5 == 0:
            elapsed = time.time() - t_start
            print(f"  [{i+1}/{len(all_funcs)}] {name} {time.time()-t0:.1f}s elapsed={elapsed:.0f}s", flush=True)

    print(f"\n完成: ok={n_ok}, fail={n_fail}, 耗时={time.time()-t_start:.0f}s", flush=True)

    for h in horizons:
        full_key = f'full_h{h}'
        print(f"\n=== IC汇总（全期_{h}日，按|IC|降序前20）===", flush=True)
        sorted_factors = sorted(results.items(),
                               key=lambda x: abs(x[1].get(full_key, {}).get('ic_mean', 0)),
                               reverse=True)
        print(f"{'因子':>10s} | {f'15-20_h{h}':>10s} {f'21-26_h{h}':>10s} {full_key:>10s}")
        print("-" * 50)
        for name, segs in sorted_factors[:20]:
            ic1 = segs.get(f'2015-2020_h{h}', {}).get('ic_mean', 0)
            ic2 = segs.get(f'2021-2026_h{h}', {}).get('ic_mean', 0)
            ic_full = segs.get(full_key, {}).get('ic_mean', 0)
            print(f"{name:>10s} | {ic1:>+10.4f} {ic2:>+10.4f} {ic_full:>+10.4f}")

        print(f"\n=== 总体统计（全期_{h}日）===", flush=True)
        ic_means = [v.get(full_key, {}).get('ic_mean', 0) for v in results.values()]
        t_vals = [abs(v.get(full_key, {}).get('t_value', 0)) for v in results.values()]
        print(f"因子总数: {len(results)}")
        print(f"|IC|>0.02: {sum(1 for x in ic_means if abs(x) > 0.02)}")
        print(f"|t|>2: {sum(1 for x in t_vals if x > 2)}")

    rows = []
    for name, segs in results.items():
        row = {'factor': name}
        for seg_name in seg_masks:
            for h in horizons:
                key = f"{seg_name}_h{h}"
                s = segs.get(key, {})
                row[f'{key}_ic'] = s.get('ic_mean', 0)
                row[f'{key}_ir'] = s.get('ic_ir', 0)
                row[f'{key}_t'] = s.get('t_value', 0)
                row[f'{key}_win'] = s.get('win_rate', 0)
                row[f'{key}_n'] = s.get('n', 0)
        rows.append(row)
    saved = store.finalize(results, pd.DataFrame(rows), backend.describe(),
                           'ic_results_3x3.json', 'factor_summary_3x3.csv')
    print(f"IC结果已保存: {saved['json']}", flush=True)
    print(f"汇总已保存: {saved['csv']}", flush=True)




if __name__ == "__main__":
    main()
