# coding=utf-8
"""Pandas daily correlation matrices, IC-priority selection and equal-weight signals.

No computation runs on import. Default: 189 raw factors, a complete 1250-day
historical window, mean(abs(daily pairwise Spearman)) < .7, rotation every
60 sessions, and 400 equal-weight stocks reselected every 5 sessions.
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
from contextlib import contextmanager
import hashlib
import inspect
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from time import monotonic

import numpy as np
import pandas as pd
import scipy

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from config.settings import DATA_PROCESSED, DATA_RAW, OUTPUT
from src.data.raw_cache import RawFactorCache
from step6_all_factors_equal_weight_signals import (
    _json_write, _load_cache, _validate_axes, _write_flags, compose_equal_weight,
)
from step6_multifactor_rotation_signals import (
    load_flags, signal_tradable, map_symbol, sha256_file, write_csv,
)
from src.strategy.style_neutral_model import _industry_mapping, _style_panel
from src.strategy import rolling_factor_correlation as correlation
from src.strategy import pandas_factor_correlation as pandas_correlation

HOLDING_DAYS = 5
EXPECTED_FACTOR_COUNT = 189
EXCLUDED_FACTORS = {"alpha30", "alpha138"}
FACTOR_NAME = "rolling_daily_correlation_equal_weight"


def _digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _array_digest(values):
    values = np.ascontiguousarray(values)
    h = hashlib.sha256()
    h.update(str(values.dtype).encode())
    h.update(str(values.shape).encode())
    h.update(memoryview(values).cast("B"))
    return h.hexdigest()


@contextmanager
def _writer_lock(path):
    """OS-released lock; a terminated process never leaves an active lock."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        stream.seek(0, os.SEEK_END)
        if stream.tell() == 0:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f"另一个进程正在写入同一目录：{path}") from exc
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == "nt":
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


class PreparedFactorStore:
    """Lossless per-factor scratch .npy; bounded open maps, no 189-panel RAM load."""

    def __init__(self, cache, factors, work_dir, max_open=4):
        self.cache, self.factors = cache, tuple(factors)
        self.identity = {"schema": 1, "raw_cache": cache.metadata["fingerprint"],
                         "shape": list(cache.shape), "dtype": "float64", "factors": list(factors)}
        self.root = Path(work_dir) / "rolling_corr_raw" / _digest_json(self.identity)
        self.root.mkdir(parents=True, exist_ok=True)
        self.max_open, self._maps, self._verified = max_open, OrderedDict(), set()
        needed = sum(int(np.prod(cache.shape)) * 8 for name in factors
                     if not (self.root / f"{name}.json").is_file())
        if shutil.disk_usage(self.root).free < needed + 16 * 1024 * 1024:
            raise OSError(f"本机工作目录空间不足，尚需约{needed / 1e9:.2f} GB：{self.root}")
        print(f"原始值工作目录：{self.root}；尚需解压约{needed / 1e9:.2f} GB", flush=True)

    def get(self, name):
        if name not in self.factors:
            raise ValueError(f"因子不属于当前候选池：{name}")
        if name in self._maps:
            self._maps.move_to_end(name)
            return self._maps[name]
        path, record_path = self.root / f"{name}.npy", self.root / f"{name}.json"
        with _writer_lock(self.root / f".{name}.lock"):
            if record_path.exists():
                record = json.loads(record_path.read_text(encoding="utf-8"))
                if record.get("identity") != self.identity or record.get("factor") != name:
                    raise ValueError(f"原始值工作缓存身份不匹配：{name}")
                if not path.is_file() or path.stat().st_size != record.get("size"):
                    raise ValueError(f"原始值工作缓存丢失或大小错误：{name}")
                if name not in self._verified and sha256_file(path) != record.get("sha256"):
                    raise ValueError(f"原始值工作缓存SHA256不符：{name}")
            else:
                # A data-only file after interruption was never committed.
                values = self.cache.load_factor(name)
                if values.shape != self.cache.shape:
                    raise ValueError(f"原始因子形状错误：{name}")
                temporary = path.with_suffix(".npy.tmp")
                with temporary.open("wb") as stream:
                    np.save(stream, np.asarray(values, dtype=np.float64), allow_pickle=False)
                    stream.flush()
                    os.fsync(stream.fileno())
                del values
                temporary.replace(path)
                _json_write(record_path, {"identity": self.identity, "factor": name,
                                         "size": path.stat().st_size, "sha256": sha256_file(path)})
                print(f"已准备原始因子：{name}", flush=True)
        value = np.load(path, mmap_mode="r", allow_pickle=False)
        if value.shape != self.cache.shape or value.dtype != np.float64:
            raise ValueError(f"原始值工作缓存数组无效：{name}")
        self._verified.add(name)
        self._maps[name] = value
        # Dropping a mapping reference is safe even if a caller still holds it.
        if len(self._maps) > self.max_open:
            self._maps.popitem(last=False)
        return value

    def close(self):
        self._maps.clear()

    def read_block(self, names, start, end):
        """Read one date block with one mapped-file open per factor, not per day."""
        names = list(names)
        if (not names or len(set(names)) != len(names)
                or any(name not in self.factors for name in names)
                or not 0 <= start < end <= self.cache.shape[0]):
            raise ValueError("因子工作块的名称或日期范围无效")
        block = np.empty((end - start, self.cache.shape[1], len(names)), dtype=np.float64)
        for j, name in enumerate(names):
            block[:, :, j] = self.get(name)[start:end]
        return block


def build_schedules(dates, start, end, max_periods=None):
    axis = pd.DatetimeIndex(pd.to_datetime(dates))
    if axis.hasnans or not axis.is_unique or not axis.is_monotonic_increasing:
        raise ValueError("日期轴必须有效、严格升序且唯一")
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    if pd.isna(start) or pd.isna(end) or start > end:
        raise ValueError("起止日期无效")
    if max_periods is not None and (type(max_periods) is not int or max_periods < 1):
        raise ValueError("max_periods须为正整数")
    valid = np.flatnonzero((axis >= start) & (axis <= end))
    if not len(valid):
        raise ValueError("区间内没有交易日")
    rows = []
    for t in range(int(valid[0]), int(valid[-1]) + 1, HOLDING_DAYS):
        if t + HOLDING_DAYS + 1 > valid[-1]:
            break
        rows.append({"index": t, "period_id": len(rows) + 1,
                     "signal_date": axis[t].strftime("%Y-%m-%d"),
                     "entry_date": axis[t + 1].strftime("%Y-%m-%d"),
                     "exit_order_date": axis[t + 5].strftime("%Y-%m-%d"),
                     "exit_date": axis[t + 6].strftime("%Y-%m-%d")})
        if max_periods is not None and len(rows) >= max_periods:
            break
    if not rows:
        raise ValueError("区间不足一个完整五日持仓周期及T+6观察日")
    return rows


def make_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2021-01-01")
    parser.add_argument("--end", default="2026-08-31")
    parser.add_argument("--lookback", type=int, default=1250)
    parser.add_argument("--rotation-days", type=int, default=60)
    parser.add_argument("--max-correlation", type=float, default=0.7)
    parser.add_argument("--min-corr-days", type=int, default=1000)
    parser.add_argument("--min-ic-days", type=int, default=1000)
    parser.add_argument("--min-stocks", type=int, default=20)
    parser.add_argument("--n-factors", type=int, default=None,
                        help="只保留相关性筛选后的前 N 个因子；默认保留全部入选因子")
    parser.add_argument("--top-n", type=int, default=400)
    parser.add_argument("--candidate-n", type=int, default=None,
                        help="默认等于top-n；显式增加才允许信号日缺行情时顺延")
    parser.add_argument("--max-periods", type=int, default=None)
    parser.add_argument("--work-dir", type=Path, default=Path(os.environ.get(
        "GTJA_WORK_DIR", str(Path(tempfile.gettempdir()) / "gtja191_work"))))
    parser.add_argument("--corr-cache-dir", type=Path,
                        default=Path(DATA_PROCESSED) / "factor_corr_daily")
    parser.add_argument("--corr-batch-days", type=int, default=16,
                        help="一次读取的日期块大小，控制内存；改变此参数可继续复用缓存")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--resume", action="store_true")
    return parser


def _validate(args):
    args.candidate_n = args.top_n if args.candidate_n is None else args.candidate_n
    if (args.lookback < HOLDING_DAYS or args.rotation_days < HOLDING_DAYS
            or args.rotation_days % HOLDING_DAYS or args.min_stocks < 2
            or not 1 <= args.min_corr_days <= args.lookback
            or not 1 <= args.min_ic_days <= args.lookback - HOLDING_DAYS + 1
            or args.top_n < 1 or args.candidate_n < args.top_n or args.corr_batch_days < 1
            or not np.isfinite(args.max_correlation) or not 0 <= args.max_correlation < 1
            or (args.n_factors is not None and args.n_factors < 1)
            or (args.max_periods is not None and args.max_periods < 1)):
        raise ValueError("窗口、有效样本门槛或选股参数无效；因子更新间隔必须为5的倍数")
    if args.output_dir is None:
        threshold = format(args.max_correlation, ".12g").replace(".", "p")
        factor_suffix = f"_n{args.n_factors}f" if args.n_factors is not None else ""
        args.output_dir = Path(OUTPUT) / "goldminer_multifactor" / (
            f"signals_rolling_corr{args.lookback}_rotate{args.rotation_days}_abs{threshold}"
            f"{factor_suffix}_top{args.top_n}_pandas")


def _code_hashes():
    objects = {"generator": Path(__file__), "correlation": Path(inspect.getfile(correlation)),
               "pandas_correlation": Path(inspect.getfile(pandas_correlation)),
               "equal_weight_helpers": Path(inspect.getfile(compose_equal_weight)),
               "signal_helpers": Path(inspect.getfile(load_flags)),
               "style_sample_helpers": Path(inspect.getfile(_style_panel)),
               "raw_cache": Path(inspect.getfile(RawFactorCache))}
    return {name: sha256_file(path) for name, path in objects.items()}


def _verify_output(folder, identity):
    saved = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if saved.get("complete") is not True or saved.get("run_identity") != identity:
        raise ValueError("已存在输出未完成或参数/上游/代码不同，请指定新输出目录")
    for filename, spec in saved["files"].items():
        if sha256_file(folder / filename) != spec["sha256"]:
            raise ValueError(f"已完成输出文件损坏：{filename}")


def run(args):
    _validate(args)
    cache = _load_cache(DATA_PROCESSED)
    dates = np.load(Path(DATA_PROCESSED) / "dates.npy", allow_pickle=True)
    stocks = np.load(Path(DATA_PROCESSED) / "stocks.npy", allow_pickle=True).astype(str)
    _validate_axes(cache, DATA_PROCESSED, dates, stocks)
    if any(not symbol.endswith((".SH", ".SZ")) for symbol in stocks):
        raise ValueError("股票轴含非沪深股票，不能与当前剔除北交所的实验混用")
    columns = json.loads(cache.load_artifact("daily_ic_columns.json").read_text(encoding="utf-8"))
    if not isinstance(columns, list) or len(set(columns)) != len(columns):
        raise ValueError("IC因子轴无效或重复")
    factors = sorted(name for name in columns if name not in EXCLUDED_FACTORS)
    if len(factors) != EXPECTED_FACTOR_COUNT:
        raise ValueError(f"本实验要求{EXPECTED_FACTOR_COUNT}个候选因子，当前为{len(factors)}个")
    schedules = build_schedules(dates, args.start, args.end, args.max_periods)
    if schedules[0]["index"] < args.lookback:
        raise ValueError("首个筛选日之前不足完整历史窗口，不缩短1250日规则")
    ic_path = cache.load_artifact("ic_h5.npy")
    ic = np.load(ic_path, allow_pickle=False)
    if ic.shape != (len(dates), len(columns)):
        raise ValueError("每日五日IC与股票/日期轴不一致")
    ic = ic[:, [columns.index(name) for name in factors]]
    flags_path = Path(DATA_RAW) / "stock_flags.parquet"
    industry_path = Path(DATA_RAW) / "申万一级行业分类_最新版.csv"
    identity = {"schema": 1, "raw_cache_fingerprint": cache.metadata["fingerprint"],
                "factor_names": factors, "dates_sha256": sha256_file(Path(DATA_PROCESSED) / "dates.npy"),
                "stocks_sha256": sha256_file(Path(DATA_PROCESSED) / "stocks.npy"),
                "ic_sha256": sha256_file(ic_path), "flags_sha256": sha256_file(flags_path),
                "industry_sha256": sha256_file(industry_path), "code": _code_hashes(),
                "lookback": args.lookback, "rotation_days": args.rotation_days,
                "threshold": args.max_correlation, "min_corr_days": args.min_corr_days,
                "min_ic_days": args.min_ic_days, "min_stocks": args.min_stocks,
                "top_n": args.top_n, "candidate_n": args.candidate_n,
                "schedules": schedules, "holding_days": HOLDING_DAYS,
                "min_coverage": 0.5,
                "correlation_backend": "pandas_daily_matrix_spearman",
                "environment": {"numpy": np.__version__, "pandas": pd.__version__,
                                "scipy": scipy.__version__}}
    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    pending = args.output_dir.with_name("." + args.output_dir.name + ".pending")
    with _writer_lock(args.output_dir.with_name("." + args.output_dir.name + ".lock")):
        if args.output_dir.exists():
            if not args.resume:
                raise FileExistsError("输出目录已存在，请换目录；相同版本可用--resume校验复用")
            _verify_output(args.output_dir, identity)
            print(f"完整信号已存在并通过校验：{args.output_dir}", flush=True)
            return args.output_dir
        if pending.exists():
            state = json.loads((pending / "run_state.json").read_text(encoding="utf-8"))
            if state.get("identity") != identity or not args.resume:
                raise ValueError("存在未完成信号：相同参数加--resume，其他参数请使用新输出目录")
        else:
            pending.mkdir()
            _json_write(pending / "run_state.json", {"identity": identity})
        _generate(args, cache, dates, stocks, factors, ic, schedules, pending, identity,
                  flags_path, industry_path)
        pending.rename(args.output_dir)
    print(f"信号已完成：{args.output_dir}；未启动掘金回测", flush=True)
    return args.output_dir


def _generate(args, cache, dates, stocks, factors, ic, schedules, output, identity,
              flags_path, industry_path):
    needed = {row[key] for row in schedules for key in
              ("signal_date", "entry_date", "exit_order_date")}
    flags, by_date = load_flags(flags_path, needed)
    with np.load(Path(DATA_PROCESSED) / "panel.npz") as z:
        panel = {name: z[name] for name in ("quote_close", "quote_valid", "ipo_eligible", "circ_mv")}
    eligible = panel["quote_valid"] & panel["ipo_eligible"]
    industry, _ = _industry_mapping(stocks)
    styles = _style_panel(panel, eligible)
    signal_indices = [row["index"] for row in schedules]
    bases = eligible[signal_indices] & (industry[None, :] >= 0) & np.isfinite(styles[:, signal_indices]).all(axis=0)
    del styles, panel
    corr_identity = {"raw_cache_fingerprint": cache.metadata["fingerprint"], "factor_names": factors,
                     "dates_sha256": identity["dates_sha256"], "stocks_sha256": identity["stocks_sha256"],
                     "eligibility_sha256": _array_digest(eligible),
                     "code": {name: identity["code"][name] for name in ("correlation", "pandas_correlation")}}
    store = PreparedFactorStore(cache, factors, args.work_dir)
    targets, output_schedules, rotations, selections, exclusions, comparisons = [], [], [], [], [], []
    samples, factor_diagnostics = [], []
    rotation_step = args.rotation_days // HOLDING_DAYS
    current, rotation_date = None, None
    try:
        block_mb = args.corr_batch_days * len(stocks) * len(factors) * 8 / 1e6
        print(f"pandas日截面批量相关性；原始数据块约{block_mb:.1f} MB（另有矩阵计算开销）", flush=True)
        with pandas_correlation.PandasDailyCorrelationCache(
                args.corr_cache_dir, corr_identity, store.get, eligible,
                factor_names=factors, min_stocks=args.min_stocks,
                batch_days=args.corr_batch_days, row_block_loader=store.read_block) as corr:
            for p, row in enumerate(schedules):
                t, day = row["index"], row["signal_date"]
                if p % rotation_step == 0:
                    print(f"{day}：筛选全部{len(factors)}个候选，窗口{str(dates[t-args.lookback])[:10]}至{str(dates[t-1])[:10]}", flush=True)
                    candidates, unavailable = correlation.rank_candidates(
                        ic, factors, t, lookback=args.lookback, holding_days=HOLDING_DAYS,
                        min_ic_days=args.min_ic_days)
                    if not candidates:
                        raise ValueError(f"{day} 没有可用历史IC，不生成相关性或股票信号")
                    reported_days, progress_time = 0, monotonic()
                    def matrix_progress(report):
                        nonlocal reported_days, progress_time
                        done, total = report["prepared_days"], report["total_days"]
                        if done == total or done - reported_days >= 50 or monotonic() - progress_time >= 20:
                            print(f"{day}：日相关矩阵{done}/{total}，本窗口新增计算{report['computed_days']}日", flush=True)
                            reported_days, progress_time = done, monotonic()
                    corr.prepare_window(t - args.lookback, t,
                                        min_days=args.min_corr_days, progress=matrix_progress)
                    checks_done, last_report = 0, monotonic()
                    def pair(a, b):
                        nonlocal checks_done, last_report
                        report = corr.mean_abs(a, b, t - args.lookback, t, min_days=args.min_corr_days)
                        checks_done += 1
                        if monotonic() - last_report >= 20:
                            print(f"{day}：已核对{checks_done}对因子；当前{a}/{b}，有效{report['valid_days']}日", flush=True)
                            last_report = monotonic()
                        return report
                    current, rejected, checked = correlation.select_uncorrelated(
                        candidates, pair, threshold=args.max_correlation)
                    if args.n_factors is not None:
                        current = current[:args.n_factors]
                    if not current:
                        raise ValueError(f"{day} 没有可用因子，不跳过或放宽阈值")
                    rotation_date = day
                    for j, item in enumerate(current, 1):
                        selections.append({"rotation_date": day, "selection_order": j,
                                           "factor": item["factor"], "ic_mean": item["ic_mean"],
                                           "ic_days": item["ic_days"], "direction": item["direction"],
                                           "factor_weight": item["direction"] / len(current)})
                    for item in unavailable + rejected:
                        exclusions.append({"rotation_date": day, **item})
                    for item in checked:
                        comparisons.append({"rotation_date": day, **item})
                    mature_last = min(t - 1, t - HOLDING_DAYS)
                    rotations.append({"rotation_date": day, "window_start": str(dates[t-args.lookback])[:10],
                                      "window_end": str(dates[t-1])[:10], "lookback_days": args.lookback,
                                      "last_mature_ic_signal_date": str(dates[mature_last])[:10],
                                      "last_mature_ic_label_end_date": str(dates[mature_last + HOLDING_DAYS])[:10],
                                      "candidate_count": len(factors), "ranked_count": len(candidates),
                                      "selected_count": len(current), "correlation_rejected": len(rejected),
                                      "ic_excluded": len(unavailable)})
                    print(f"{day}：入选{len(current)}个因子：{[v['factor'] for v in current]}", flush=True)
                base = bases[p] & np.isin(stocks, list(signal_tradable(by_date, day)))
                # Copy each row before another mapping is opened/evicted.
                raw = np.stack([np.array(store.get(item["factor"])[t], copy=True) for item in current])
                score, sample, coverage, diagnostics = compose_equal_weight(
                    raw, base, np.array([item["direction"] for item in current]))
                if not any(item["status"] == "ok" for item in diagnostics):
                    raise ValueError(f"{day} 全部因子截面无效，不生成任意排名")
                if sample.sum() < args.candidate_n:
                    raise ValueError(f"{day} 有效股票{sample.sum()}只，少于候选数量；不跳过周期")
                valid = np.flatnonzero(sample)
                order = valid[np.lexsort((stocks[valid], -score[valid]))][:args.candidate_n]
                schedule = {key: row[key] for key in
                            ("period_id", "signal_date", "entry_date", "exit_order_date", "exit_date")}
                schedule.update(target_count=args.top_n, candidate_count=len(order), factor=FACTOR_NAME)
                output_schedules.append(schedule)
                for rank, i in enumerate(order, 1):
                    targets.append({"period_id": row["period_id"], "signal_date": day,
                                    "entry_date": row["entry_date"], "exit_date": row["exit_date"],
                                    "local_symbol": stocks[i], "symbol": map_symbol(stocks[i]),
                                    "factor": FACTOR_NAME, "factor_value": float(score[i]), "rank": rank,
                                    "weight": 1.0 / args.top_n, "coverage": float(coverage[i])})
                samples.append({"period_id": row["period_id"], "signal_date": day,
                                "rotation_date": rotation_date, "n_factors": len(current),
                                "base_stocks": int(base.sum()), "sample_stocks": int(sample.sum()),
                                "sample_symbols_sha256": hashlib.sha256("\n".join(stocks[sample]).encode()).hexdigest(),
                                "constant_or_unavailable_factors": sum(d["status"] != "ok" for d in diagnostics)})
                factor_diagnostics.extend({"signal_date": day, "factor": item["factor"], **d}
                                          for item, d in zip(current, diagnostics))
                print(f"{p+1}/{len(schedules)} {day}：因子{len(current)}个，有效股票{sample.sum()}只，目标{args.top_n}只", flush=True)
            cache_fingerprint = corr.fingerprint
    finally:
        store.close()
    tables = {"schedules.csv": output_schedules, "targets.csv": targets,
              "calendar.csv": [{"date": str(dates[t])[:10]} for t in
                               range(schedules[0]["index"], schedules[-1]["index"] + 7)],
              "factor_rotations.csv": rotations, "factor_selection.csv": selections,
              "factor_rejections.csv": exclusions, "correlation_checks.csv": comparisons,
              "sample_diagnostics.csv": samples, "factor_diagnostics.csv": factor_diagnostics}
    empty_fields = {"factor_rejections.csv": ["rotation_date", "factor", "reason"],
                    "correlation_checks.csv": ["rotation_date", "factor", "selected_factor", "mean_abs", "valid_days", "total_days"]}
    files = {}
    for filename, rows in tables.items():
        # Rejections have different reasons/diagnostics; preserve all fields.
        fields = list(dict.fromkeys(key for item in rows for key in item)) if rows else empty_fields[filename]
        write_csv(output / filename, rows, fields)
        files[filename] = {"rows": len(rows), "sha256": sha256_file(output / filename)}
    flag_metadata = _write_flags(output, targets, output_schedules, flags)
    for name, spec in flag_metadata.items():
        files[f"{name}_flags.csv"] = {"rows": spec["rows"], "sha256": spec["sha256"]}
    manifest = {"schema_version": 1, "complete": True, "run_identity": identity,
                "created_at_utc": pd.Timestamp.now(tz="UTC").isoformat(), "factor": FACTOR_NAME,
                "factor_representation": "raw_factor", "factor_names": factors,
                "excluded_factors": sorted(EXCLUDED_FACTORS), "correlation_cache_fingerprint": cache_fingerprint,
                "correlation_metric": "mean(abs(daily_pairwise_cross_section_spearman))",
                "correlation_backend": "pandas_daily_matrix_spearman",
                "correlation_matrix_storage": "signed upper triangle and pair stock counts per date",
                "execution_options": {"corr_batch_days": args.corr_batch_days},
                "correlation_sample_step": 1, "correlation_window": "[T-lookback,T)",
                "selection": "greedy survivors by descending abs(mean mature 5-day IC), ties by factor name",
                "factor_count_rule": (f"first {args.n_factors} greedy survivors; no claim of maximum-cardinality set"
                                      if args.n_factors is not None
                                      else "all greedy survivors; no top-k cap and no claim of maximum-cardinality set"),
                "n_factors": args.n_factors,
                "direction_rule": "sign of same-window mean mature IC, frozen until next factor rotation",
                "ic_maturity_rule": "signal_index + 5 <= rotation_index; known at rotation close",
                "factor_transform": "raw cross-section zscore; equal absolute factor weights 1/K",
                "missing_factor_rule": "coverage>=0.5; missing or constant contribution zero; fixed divisor K",
                "signal_sample": "quotes/IPO/flags/industry and three-style availability aligned with all-raw equal-weight baseline",
                "correlation_sample": "historical same-day quote_valid & ipo_eligible and pairwise finite raw values",
                "sample_uses_future_returns": False, "exclude_exchanges": ["BJSE"],
                "holding_period_days": 5, "rebalance_days": 5, "frequency": "1d",
                "top_n": args.top_n, "candidate_n": args.candidate_n, "rotation_days": args.rotation_days,
                "lookback_days": args.lookback, "correlation_threshold": args.max_correlation,
                "min_corr_days": args.min_corr_days, "min_ic_days": args.min_ic_days,
                "min_stocks": args.min_stocks, "min_coverage": .5,
                "first_signal_date": output_schedules[0]["signal_date"],
                "last_signal_date": output_schedules[-1]["signal_date"],
                "period_count": len(output_schedules), "target_row_count": len(targets),
                "calendar_row_count": len(tables["calendar.csv"]), "flags": flag_metadata, "files": files}
    _json_write(output / "manifest.json", manifest)


def main(argv=None):
    parser = make_parser()
    args = parser.parse_args(argv)
    try:
        _validate(args)
    except ValueError as exc:
        parser.error(str(exc))
    return run(args)


if __name__ == "__main__":
    main()
