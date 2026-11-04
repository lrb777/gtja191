# coding=utf-8
"""
Step3: 行业+市值中性化后的5日、10日IC分析（修正版）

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
from src.data.run_resume import run_signature, load_resume, newest_raw_ic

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
        mask = ~(np.isnan(f) | np.isnan(mv))
        nv = mask.sum()
        if nv < 50:
            continue

        f_v = f[mask]
        mv_v = mv[mask]
        D_v = dummies[mask]

        X = np.column_stack([D_v, mv_v, np.ones(nv)])
        XtX = X.T @ X
        Xty = X.T @ f_v
        try:
            beta = np.linalg.solve(XtX, Xty)
            pred = X @ beta
            residual[t, mask] = f_v - pred
        except np.linalg.LinAlgError:
            continue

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
    args = backend_arguments('191因子计算、中性化与5日/10日IC分析')
    backend = ComputingBackend(args.backend, args.device)
    print('计算后端: ' + json.dumps(backend.describe(), ensure_ascii=False), flush=True)
    print('行业/市值OLS中性化沿用CPU；所选后端用于因子和IC。', flush=True)
    output = Path(args.output_dir).expanduser().resolve() if getattr(args, 'output_dir', None) else OUTPUT
    all_funcs = get_all_alpha_funcs()
    extra_inputs = (DATA_RAW / '申万一级行业分类_最新版.csv',)
    metadata = run_signature('step3', DATA_PROCESSED, PREDICTION_HORIZONS, backend, all_funcs, extra_inputs)
    resume_path = getattr(args, 'resume', None)
    restored = load_resume(resume_path, metadata, all_funcs)
    metadata['resumed_from'] = str(resume_path) if resume_path else None
    raw_ic_path = newest_raw_ic(output, output / 'ic_results_3x3.json', metadata)
    raw_ic = {}
    if raw_ic_path.is_file():
        raw_bytes = raw_ic_path.read_bytes()
        raw_ic = json.loads(raw_bytes.decode('utf-8'))
        metadata['raw_ic_source'] = {'path': str(raw_ic_path), 'sha256': hashlib.sha256(raw_bytes).hexdigest()}
    store = ResultStore(output, 'step3', metadata)
    if restored:
        print(f'恢复已完成因子: {len(restored)} 个，跳过重复计算。', flush=True)
    print("=" * 60)
    print("Step3: 行业+市值中性化IC分析（修正版）")
    print("=" * 60)

    print("\n加载面板数据...", flush=True)
    panel = np.load(DATA_PROCESSED / "panel.npz")
    dates = np.load(DATA_PROCESSED / "dates.npy", allow_pickle=True)
    stocks = np.load(DATA_PROCESSED / "stocks.npy", allow_pickle=True)
    T, N = panel["close"].shape
    print(f"  T={T}, N={N}", flush=True)

    data = {k: panel[k] for k in panel.files}
    if run_signature('step3', DATA_PROCESSED, PREDICTION_HORIZONS, backend, all_funcs, extra_inputs)['fingerprint'] != metadata['fingerprint']:
        raise RuntimeError('面板或行业分类在加载期间发生变化，请停止其他写入后重新运行。')
    horizons = PREDICTION_HORIZONS
    fwd_rets = {h: build_forward_returns(data, h, dates=dates) for h in horizons}
    circ_mv = data["circ_mv"]

    # 行业分类
    print("加载行业分类...", flush=True)
    industry, n_ind = load_industry_mapping(stocks)
    valid_ind = (industry >= 0).sum()
    print(f"  行业数: {n_ind}, 有行业分类的股票: {valid_ind}/{N}", flush=True)
    dummies = build_dummy_matrix(industry, n_ind)

    # log市值
    print("计算log市值...", flush=True)
    log_mv = np.log(circ_mv)
    log_mv = np.where(circ_mv > 0, log_mv, np.nan)

    # 时间段
    seg_masks = evaluation_masks(dates)

    # 加载原始IC用于对比
    if raw_ic:
        print(f"  已加载原始IC: {len(raw_ic)} 个因子，来源: {raw_ic_path}", flush=True)

    # 计算因子
    print(f"\n计算191因子 + 中性化 + IC（修正版）...", flush=True)
    print(f"  共 {len(all_funcs)} 个因子\n", flush=True)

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
                dt_neut = 0.0
                print(f'  SKIP: {name} {error}', flush=True)
            else:
                # 中性化
                t1 = time.time()
                factor_neut = neutralize_factor(factor, dummies, log_mv)
                dt_neut = time.time() - t1
                results[name] = {}
                for h in horizons:
                    daily_ic = backend.daily_rank_ic(factor_neut, fwd_rets[h])
                    for seg_name, seg_mask in seg_masks.items():
                        ic_arr = daily_ic[seg_mask]
                        ic_arr = ic_arr[np.isfinite(ic_arr)]
                        key = f"{seg_name}_h{h}"
                        results[name][key] = compute_ic_stats(ic_arr)
                n_ok += 1
            dt_total = time.time() - t0
            if dt_total > 15:
                print(f"  SLOW: {name} total={dt_total:.1f}s (factor={dt_factor:.1f}s, neut={dt_neut:.1f}s, ic={dt_total-dt_neut-dt_factor:.1f}s)", flush=True)
        except Exception as e:
            results[name] = {}
            n_fail += 1
            status, error = 'error', f'{type(e).__name__}: {e}'
            print(f"  ERROR: {name} {e}", flush=True)
            if backend.name == 'cuda':
                fatal_error = e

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

    # 对比表
    for h in horizons:
        full_key = f'full_h{h}'
        print("\n" + "=" * 100)
        print(f"=== 中性化IC vs 原始IC 对比（全期_{h}日，按|中性化IC|降序前30）===")
        print("=" * 100)
        print(f"{'因子':>10s} | {'原始IC':>8s} {'中性IC':>8s} {'变化%':>7s} | {'原始t':>8s} {'中性t':>8s} | {'原始IR':>7s} {'中性IR':>7s}")
        print("-" * 100)

        sorted_factors = sorted(results.items(),
                               key=lambda x: abs(x[1].get(full_key, {}).get('ic_mean', 0)),
                               reverse=True)
        for name, segs in sorted_factors[:30]:
            neut_s = segs.get(full_key, {})
            n_ic = neut_s.get('ic_mean', 0)
            n_t = neut_s.get('t_value', 0)
            n_ir = neut_s.get('ic_ir', 0)

            raw_s = raw_ic.get(name, {}).get(full_key, {})
            r_ic = raw_s.get('ic_mean', 0)
            r_t = raw_s.get('t_value', 0)
            r_ir = raw_s.get('ic_ir', 0)

            change = ((n_ic - r_ic) / abs(r_ic) * 100) if abs(r_ic) > 0.001 else 0
            print(f"{name:>10s} | {r_ic:>+8.4f} {n_ic:>+8.4f} {change:>+6.1f}% | {r_t:>+8.1f} {n_t:>+8.1f} | {r_ir:>+7.3f} {n_ir:>+7.3f}")

        # 总体统计
        print(f"\n=== 总体统计（全期_{h}日）===")
        raw_ics = [abs(raw_ic.get(n, {}).get(full_key, {}).get('ic_mean', 0)) for n in results]
        neut_ics = [abs(v.get(full_key, {}).get('ic_mean', 0)) for v in results.values()]
        raw_ts = [abs(raw_ic.get(n, {}).get(full_key, {}).get('t_value', 0)) for n in results]
        neut_ts = [abs(v.get(full_key, {}).get('t_value', 0)) for v in results.values()]

        print(f"{'指标':>15s} | {'原始':>8s} {'中性化':>8s}")
        print("-" * 40)
        print(f"{'|IC|均值':>15s} | {np.mean(raw_ics):>8.4f} {np.mean(neut_ics):>8.4f}")
        print(f"{'|IC|>0.02':>15s} | {sum(1 for x in raw_ics if x > 0.02):>8d} {sum(1 for x in neut_ics if x > 0.02):>8d}")
        print(f"{'|IC|>0.05':>15s} | {sum(1 for x in raw_ics if x > 0.05):>8d} {sum(1 for x in neut_ics if x > 0.05):>8d}")
        print(f"{'|t|>2':>15s} | {sum(1 for x in raw_ts if x > 2):>8d} {sum(1 for x in neut_ts if x > 2):>8d}")

    # CSV
    rows = []
    for name, segs in results.items():
        row = {'factor': name}
        for seg_name in seg_masks:
            for h in horizons:
                key = f"{seg_name}_h{h}"
                s = segs.get(key, {})
                raw_s = raw_ic.get(name, {}).get(key, {})
                row[f'{key}_neut_ic'] = s.get('ic_mean', 0)
                row[f'{key}_raw_ic'] = raw_s.get('ic_mean', 0)
                row[f'{key}_neut_t'] = s.get('t_value', 0)
                row[f'{key}_raw_t'] = raw_s.get('t_value', 0)
                row[f'{key}_neut_ir'] = s.get('ic_ir', 0)
                row[f'{key}_raw_ir'] = raw_s.get('ic_ir', 0)
        rows.append(row)
    saved = store.finalize(results, pd.DataFrame(rows), backend.describe(),
                           'ic_results_neutralized.json', 'factor_summary_neutralized.csv')
    print(f"中性化IC已保存: {saved['json']}", flush=True)
    print(f"对比汇总已保存: {saved['csv']}", flush=True)


if __name__ == "__main__":
    main()
