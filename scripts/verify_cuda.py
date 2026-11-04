"""Compare the CPU and CUDA backends on synthetic inputs only.

This command never opens a real panel or recalculates research output. Exit 0
means every factor, missing-value mask and daily 5/10-day IC passed. Exit 1
means a difference/error was found; exit 2 means CUDA could not be started.
Timings include result transfers and are specific to the synthetic shape.
"""
from __future__ import annotations

import argparse
import importlib
import inspect
import json
from pathlib import Path
import sys
import time
import warnings

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

FACTOR_MODULES = (
    "alpha_001_050", "alpha_051_100", "alpha_101_150", "alpha_151_191",
)


def factor_functions():
    """Discover the original 191 functions without importing a run script."""
    result = {}
    for module_name in FACTOR_MODULES:
        module = importlib.import_module("src.factors." + module_name)
        for name, function in inspect.getmembers(module, inspect.isfunction):
            if name.startswith("alpha") and name[5:].isdigit():
                result[name] = function
    result = dict(sorted(result.items(), key=lambda item: int(item[0][5:])))
    if len(result) != 191:
        raise RuntimeError(f"Expected 191 factors, found {len(result)}")
    return result


def synthetic_fixture(days=400, stocks=64, missing=False, seed=191):
    """Float64 OHLCV with exact cross-sectional ties and optional NaN/Inf.

    Quoted endpoint arrays are separate from factor input arrays, just as in
    the preprocessing contract. Benchmark arrays have the panel's (T, N)
    shape, as required by the CPU regression interface. Alpha30 remains
    all-NaN because the existing CPU factor is a stub.
    """
    rng = np.random.default_rng(seed)
    close = (np.linspace(8.0, 80.0, stocks)[None, :]
             * np.exp(np.cumsum(rng.normal(0.0001, 0.014, (days, stocks)), axis=0)))
    open_ = close * np.exp(rng.normal(0.0, 0.004, close.shape))
    high = np.maximum(open_, close) * (1 + rng.uniform(0.001, 0.025, close.shape))
    low = np.minimum(open_, close) * (1 - rng.uniform(0.001, 0.025, close.shape))
    vol = np.exp(rng.normal(12.0, 0.6, close.shape))
    vwap = (high + low + close) / 3
    data = {"open": open_, "high": high, "low": low, "close": close,
            "vol": vol, "vwap": vwap, "amount": vwap * vol}
    # Duplicate two entire histories so ranking tie handling is exercised.
    for array in data.values():
        array[:, 1] = array[:, 0]
    benchmark_close = 3000 * np.exp(np.cumsum(rng.normal(0.0, 0.009, (days, 1)), axis=0))
    benchmark_open = benchmark_close * np.exp(rng.normal(0.0, 0.003, (days, 1)))
    if missing:
        # Missing/Inf must leave rolling windows and subsequently recover.
        # Constant segments also exercise zero-variance and tie semantics.
        for name, array in data.items():
            array[30:36, 3] = np.nan
            array[140, 4] = np.inf
            array[200, 5] = -np.inf
            array[:20, 6] = np.nan
            array[80:115, 7] = array[79, 7]
            if name == "vol":
                array[270:275, 8] = 0.0
        benchmark_close[150:153] = np.nan
        benchmark_open[150:153] = np.nan
    data["ret"] = np.full_like(close, np.nan)
    with np.errstate(all="ignore"):
        data["ret"][1:] = close[1:] / close[:-1] - 1
    data["benchmark_close"] = np.broadcast_to(benchmark_close, close.shape).copy()
    data["benchmark_open"] = np.broadcast_to(benchmark_open, close.shape).copy()
    # Build labels from the same genuine endpoint implementation used in Step2.
    from src.data.panel_utils import build_forward_returns
    valid = (np.isfinite(open_) & (open_ > 0) & np.isfinite(close)
             & (close > 0) & np.isfinite(vol) & (vol > 0))
    quote_panel = {"panel_schema_version": np.array(2),
                   "quote_open": open_.copy(), "quote_close": close.copy(),
                   "quote_valid": valid, "ipo_eligible": np.ones_like(valid)}
    returns = {h: build_forward_returns(quote_panel, h) for h in (5, 10)}
    return data, returns


def compare_arrays(cpu, cuda, rtol=1e-8, atol=1e-10):
    """Require shape, missing masks, infinity signs, and values to agree."""
    cpu, cuda = np.asarray(cpu), np.asarray(cuda)
    if cpu.shape != cuda.shape:
        return {"passed": False, "cpu_shape": list(cpu.shape),
                "cuda_shape": list(cuda.shape), "reason": "shape mismatch"}
    nan_diff = np.isnan(cpu) != np.isnan(cuda)
    posinf_diff = np.isposinf(cpu) != np.isposinf(cuda)
    neginf_diff = np.isneginf(cpu) != np.isneginf(cuda)
    finite = np.isfinite(cpu) & np.isfinite(cuda)
    value_diff = np.zeros(cpu.shape, dtype=bool)
    value_diff[finite] = ~np.isclose(cpu[finite], cuda[finite], rtol=rtol, atol=atol)
    different = nan_diff | posinf_diff | neginf_diff | value_diff
    absolute = np.abs(cpu[finite].astype(float) - cuda[finite].astype(float))
    denominator = np.maximum(np.abs(cpu[finite].astype(float)), atol)
    examples = []
    for index in np.argwhere(different)[:3]:
        key = tuple(index)
        examples.append({"index": index.tolist(), "cpu": str(cpu[key]),
                         "cuda": str(cuda[key])})
    return {"passed": not bool(different.any()),
            "nan_mask_differences": int(nan_diff.sum()),
            "positive_inf_differences": int(posinf_diff.sum()),
            "negative_inf_differences": int(neginf_diff.sum()),
            "value_differences": int(value_diff.sum()),
            "finite_pairs": int(finite.sum()),
            "max_absolute_error": float(absolute.max()) if absolute.size else None,
            "max_relative_error": float((absolute / denominator).max()) if absolute.size else None,
            "examples": examples}


def compare_ic(cpu, cuda, rtol=1e-8, atol=1e-10):
    """IC also requires identical signs, so zero-IC win rates cannot drift."""
    result = compare_arrays(cpu, cuda, rtol, atol)
    cpu, cuda = np.asarray(cpu), np.asarray(cuda)
    if cpu.shape != cuda.shape:
        return result
    finite = np.isfinite(cpu) & np.isfinite(cuda)
    sign_diff = finite & (np.sign(cpu) != np.sign(cuda))
    zero_diff = finite & ((cpu == 0) != (cuda == 0))
    result.update(sign_differences=int(sign_diff.sum()),
                  zero_differences=int(zero_diff.sum()),
                  cpu_positive_days=int((np.isfinite(cpu) & (cpu > 0)).sum()),
                  cuda_positive_days=int((np.isfinite(cuda) & (cuda > 0)).sum()),
                  cpu_negative_days=int((np.isfinite(cpu) & (cpu < 0)).sum()),
                  cuda_negative_days=int((np.isfinite(cuda) & (cuda < 0)).sum()),
                  cpu_zero_days=int((np.isfinite(cpu) & (cpu == 0)).sum()),
                  cuda_zero_days=int((np.isfinite(cuda) & (cuda == 0)).sum()))
    result["passed"] &= not bool(sign_diff.any())
    return result


def verify(cpu, cuda, factors, args):
    report = {"passed": True, "rtol": args.rtol, "atol": args.atol,
              "shape": [args.days, args.stocks], "seed": args.seed,
              "device": cuda.device_info,
              "scenarios": {}}
    for scenario in ("clean", "missing"):
        data, returns = synthetic_fixture(args.days, args.stocks, scenario == "missing", args.seed)
        rows, failures = {}, []
        cpu_time = cuda_time = 0.0
        for number, (name, function) in enumerate(factors.items(), 1):
            row = {}
            try:
                start = time.perf_counter()
                factor_cpu = cpu.factor(function, data)
                cpu_time += time.perf_counter() - start
                start = time.perf_counter()
                factor_cuda = cuda.factor(function, data)
                cuda_time += time.perf_counter() - start
                row["factor"] = compare_arrays(factor_cpu, factor_cuda, args.rtol, args.atol)
                for horizon, labels in returns.items():
                    ic_cpu = cpu.daily_rank_ic(factor_cpu, labels)
                    ic_cuda = cuda.daily_rank_ic(factor_cuda, labels)
                    row[f"ic_h{horizon}"] = compare_ic(ic_cpu, ic_cuda, args.rtol, args.atol)
                    # Separate IC implementation from factor/ranking differences.
                    fixed_input_cuda = cuda.daily_rank_ic(factor_cpu, labels)
                    row[f"ic_same_input_h{horizon}"] = compare_ic(
                        ic_cpu, fixed_input_cuda, args.rtol, args.atol)
                row["passed"] = all(value["passed"] for value in row.values())
            except Exception as error:
                row["passed"] = False
                row["error"] = f"{type(error).__name__}: {error}"
            if not row["passed"]:
                failures.append(name)
                print(f"  FAIL {scenario}: {name}", flush=True)
            rows[name] = row
            if number % 25 == 0 or number == len(factors):
                print(f"  {scenario}: {number}/{len(factors)}, failures={len(failures)}", flush=True)
        report["scenarios"][scenario] = {"passed": not failures,
            "failures": failures, "factors": rows,
            "factor_seconds_cpu": cpu_time, "factor_seconds_cuda": cuda_time}
        report["passed"] &= not bool(failures)
    return report


def benchmark(cpu, cuda, factors, args):
    """Time calls after input warmup, including copies of results to CPU."""
    data, _ = synthetic_fixture(args.days, args.stocks, seed=args.seed)
    selected = ["alpha01", "alpha21", "alpha44", "alpha69", "alpha115",
                "alpha131", "alpha149", "alpha173"]
    result = {"repeats": args.repeats, "factor_names": selected,
              "includes_result_transfers": True, "cached_inputs": True,
              "warmup_excluded": True,
              "shape": [args.days, args.stocks]}
    for name, runtime in (("cpu", cpu), ("cuda", cuda)):
        try:
            for factor_name in selected:
                runtime.factor(factors[factor_name], data)
            elapsed = []
            for _ in range(args.repeats):
                start = time.perf_counter()
                for factor_name in selected:
                    runtime.factor(factors[factor_name], data)
                elapsed.append(time.perf_counter() - start)
            result[name + "_seconds"] = elapsed
            result[name + "_median_seconds"] = float(np.median(elapsed))
        except Exception as error:
            result[name + "_error"] = f"{type(error).__name__}: {error}"
    result["cpu_over_cuda_speedup"] = (result["cpu_median_seconds"]
        / result["cuda_median_seconds"]
        if all(name + "_median_seconds" in result for name in ("cpu", "cuda")) else None)
    return result


def write_report(path, report):
    if path is None:
        return
    target = Path(path).expanduser().resolve()
    if "output" in [part.casefold() for part in target.parts]:
        raise ValueError("Verification reports must be outside any output directory")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(f"Report: {target}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--days", type=int, default=400)
    parser.add_argument("--stocks", type=int, default=64)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--seed", type=int, default=191)
    parser.add_argument("--rtol", type=float, default=1e-8)
    parser.add_argument("--atol", type=float, default=1e-10)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args(argv)
    if args.days < 400 or args.stocks < 24 or args.repeats < 1:
        parser.error("Use at least 400 days, 24 stocks and one benchmark repetition")
    if args.rtol < 0 or args.atol <= 0 or not np.isfinite([args.rtol, args.atol]).all():
        parser.error("rtol must be finite/nonnegative and atol finite/positive")
    # Reject an unsafe report location before starting any GPU work.
    if args.json and "output" in [part.casefold() for part in args.json.resolve().parts]:
        parser.error("Choose a --json path outside output directories")
    try:
        from src.execution import ComputingBackend
        cpu = ComputingBackend(mode="cpu")
        cuda = ComputingBackend(mode="cuda", device=args.device)
        if cuda.name != "cuda":
            raise RuntimeError(f"Requested CUDA but runtime selected {cuda.name!r}")
    except Exception as error:
        report = {"passed": False, "cuda_available": False,
                  "error": f"{type(error).__name__}: {error}"}
        print(f"CUDA unavailable: {report['error']}", file=sys.stderr, flush=True)
        write_report(args.json, report)
        return 2
    print(f"CUDA device: {cuda.device_info}", flush=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        factors = factor_functions()
        report = verify(cpu, cuda, factors, args)
        if args.benchmark:
            report["benchmark"] = benchmark(cpu, cuda, factors, args)
            speedup = report["benchmark"]["cpu_over_cuda_speedup"]
            print("Synthetic benchmark CPU/CUDA speedup: "
                  + (f"{speedup:.3f}x" if speedup is not None else "unavailable"), flush=True)
    # Expose any explicit compatibility/OOM fallback instead of suggesting that
    # every passing call necessarily executed entirely on the GPU.
    report["execution"] = cuda.describe()
    write_report(args.json, report)
    print("PASS: all 191 factors and 5/10-day IC agree in both scenarios."
          if report["passed"] else "FAIL: CUDA differences found; inspect the JSON report.", flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
