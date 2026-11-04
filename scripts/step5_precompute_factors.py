# coding=utf-8
"""
预计算191个因子全量值，存到磁盘。

输出: data/processed/factor_all/
  每个因子一个 key，值为 (T, N) 数组
"""
import sys, os, time, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
from config.settings import DATA_PROCESSED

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


def main():
    print("=" * 70)
    print("预计算191个因子全量值")
    print("=" * 70)

    print("\n加载面板数据（仅必要字段）...", flush=True)
    panel = np.load(DATA_PROCESSED / "panel.npz")
    # 因子函数只需要这些字段，去掉不需要的以节省内存
    needed_keys = ['open', 'high', 'low', 'close', 'vol', 'amount', 'vwap', 'ret',
                   'benchmark_open', 'benchmark_close']
    data = {k: panel[k] for k in needed_keys if k in panel.files}
    T, N = data["close"].shape
    stocks = np.load(DATA_PROCESSED / "stocks.npy", allow_pickle=True).astype(str)
    eligible = np.array([not symbol.endswith(".BJ") for symbol in stocks], dtype=bool)
    print(f"  T={T}, N={N}, 加载字段: {list(data.keys())}", flush=True)
    print(f"  剔除北交所后可用股票: {int(eligible.sum())}/{N}", flush=True)
    # 释放panel
    del panel

    all_funcs = get_all_alpha_funcs()
    print(f"  因子数: {len(all_funcs)}", flush=True)

    # 分文件存储，每个因子单独一个npy
    out_dir = DATA_PROCESSED / "factor_all"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 检查已有哪些因子；只认 alpha 因子文件，避免把 daily_ic.npy 当成因子
    existing = {name for name in all_funcs if (out_dir / f"{name}.npy").exists()}
    print(f"  已有: {len(existing)} 个因子", flush=True)

    t_start = time.time()
    n_new = 0

    for idx, (name, func) in enumerate(all_funcs.items()):
        if name in existing:
            continue
        t0 = time.time()
        try:
            factor = func(**data)
            if factor.shape == (T, N) and not np.all(np.isnan(factor)):
                np.save(out_dir / f"{name}.npy", factor)
                n_new += 1
                existing.add(name)
            else:
                print(f"  [{idx+1}/{len(all_funcs)}] {name}: 跳过", flush=True)
        except Exception as e:
            print(f"  [{idx+1}/{len(all_funcs)}] {name}: ERROR {e}", flush=True)
        finally:
            del factor

        dt = time.time() - t0
        elapsed = time.time() - t_start
        remaining = len(all_funcs) - len(existing)
        if dt > 10:
            print(f"  [{idx+1}/{len(all_funcs)}] {name}: {dt:.1f}s elapsed={elapsed:.0f}s remaining={remaining}", flush=True)
        elif (idx + 1) % 20 == 0:
            print(f"  进度: {len(existing)}/{len(all_funcs)} elapsed={elapsed:.0f}s remaining={remaining}", flush=True)

    print(f"\n计算完成: {len(existing)}/{len(all_funcs)} 个因子 (新增{n_new}), 耗时={time.time()-t_start:.0f}s", flush=True)

    # 计算每日IC并保存
    print("\n计算每日IC...", flush=True)
    import json
    date_arr = pd.to_datetime(np.load(DATA_PROCESSED / "dates.npy", allow_pickle=True))
    close = data["close"]
    open_ = data["open"]
    fwd_ret = np.full_like(close, np.nan)
    fwd_ret[:-5] = close[5:] / open_[1:-4] - 1
    T = close.shape[0]

    def compute_rank_ic(factor_row, ret_row):
        mask = ~(np.isnan(factor_row) | np.isnan(ret_row)) & eligible
        if mask.sum() < 20:
            return np.nan
        fv = factor_row[mask]
        rv = ret_row[mask]
        fr = fv.argsort().argsort().astype(np.float64)
        rr = rv.argsort().argsort().astype(np.float64)
        fr -= fr.mean()
        rr -= rr.mean()
        den = np.sqrt(np.dot(fr, fr) * np.dot(rr, rr))
        return np.dot(fr, rr) / den if den > 0 else np.nan

    # 每5天采样IC（与换仓频率一致）
    factor_names_sorted = sorted(existing)
    ic_sample_indices = list(range(0, T, 5))
    daily_ic = np.full((T, len(factor_names_sorted)), np.nan, dtype=np.float64)

    for idx, name in enumerate(factor_names_sorted):
        fv = np.load(out_dir / f"{name}.npy")
        for t in ic_sample_indices:
            daily_ic[t, idx] = compute_rank_ic(fv[t], fwd_ret[t])
        if (idx + 1) % 20 == 0:
            print(f"  IC进度: {idx+1}/{len(factor_names_sorted)}", flush=True)
        del fv

    np.save(out_dir / "daily_ic.npy", daily_ic)
    # 保存因子名顺序
    with open(out_dir / "daily_ic_columns.json", 'w') as f:
        json.dump(factor_names_sorted, f)

    # 样本内IC（2015-2020）
    sample_mask = (date_arr >= pd.Timestamp("2016-01-01")) & (date_arr < pd.Timestamp("2021-01-01"))
    sample_indices = np.where(sample_mask)[0]
    ic_results = {}
    for idx, name in enumerate(factor_names_sorted):
        vals = daily_ic[sample_indices, idx]
        vals = vals[~np.isnan(vals)]
        ic_results[name] = float(np.mean(vals)) if len(vals) > 0 else 0

    with open(out_dir / "sample_ic.json", 'w') as f:
        json.dump(ic_results, f, indent=2)
    print(f"每日IC已保存: daily_ic.npy ({daily_ic.shape})", flush=True)
    print(f"样本内IC已保存: sample_ic.json", flush=True)

    # 自动衔接信号生成
    print("\n" + "=" * 70)
    print("自动衔接：多因子轮动信号生成")
    print("=" * 70)
    os.system(f'python "{os.path.join(os.path.dirname(__file__), "step6_multifactor_rotor_signals.py")}"')


if __name__ == "__main__":
    main()
