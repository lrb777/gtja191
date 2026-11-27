# coding=utf-8
"""从合成因子生成掘金冻结信号。

读取 select_factor_combination.py --combine zscore 生成的
composite_factor.npy / dates.npy / stocks.npy，按信号日选取合成值最高的
候选股票，输出与 step6 相同结构的 manifest/schedules/targets/calendar。
信号日剔除 ST/停牌/收盘涨跌停；同时输出 entry_flags/exit_flags 供执行层使用，
exit_flags 覆盖所有历史目标股票在每个卖出执行日（exit_order_date）的状态。
"""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from config.settings import DATA_PROCESSED, DATA_RAW

HOLDING_DAYS = 5
DEFAULT_START = "2021-01-01"
DEFAULT_END = "2026-08-31"
DEFAULT_TOP_N = 200
DEFAULT_CANDIDATE_N = 500


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def map_symbol(local_symbol):
    import re
    match = re.fullmatch(r"([0-9]{6})\.(SH|SZ|BJ)", str(local_symbol))
    if match is None:
        raise ValueError(f"无法映射股票代码: {local_symbol}")
    exchange = {"SH": "SHSE", "SZ": "SZSE", "BJ": "BJSE"}[match[2]]
    return f"{exchange}.{match[1]}"


def select_top_n(factor_row, n, eligible):
    valid = np.isfinite(factor_row) & eligible
    if valid.sum() < n:
        return None
    indices = np.flatnonzero(valid)
    values = factor_row[indices]
    order = np.argsort(-values)[:n]
    return indices[order]


def main():
    parser = argparse.ArgumentParser(description="从合成因子生成掘金信号")
    parser.add_argument("--composite-dir", type=Path, required=True,
                        help="包含 composite_factor.npy/dates.npy/stocks.npy 的目录")
    parser.add_argument("--output-dir", type=Path,
                        default=PROJECT_ROOT / "output/goldminer_multifactor/signals_composite_top200_tradable")
    parser.add_argument("--start-date", default=DEFAULT_START)
    parser.add_argument("--end-date", default=DEFAULT_END)
    parser.add_argument("--top-n", type=int, default=DEFAULT_TOP_N)
    parser.add_argument("--candidate-n", type=int, default=DEFAULT_CANDIDATE_N)
    parser.add_argument("--flags-path", type=Path,
                        default=DATA_RAW / "stock_flags.parquet",
                        help="stock_flags parquet：停牌/ST/涨跌停/开盘涨跌停")
    args = parser.parse_args()
    if args.top_n < 1 or args.candidate_n < args.top_n:
        parser.error("candidate-n 必须不小于 top-n")

    composite_dir = args.composite_dir.resolve()
    composite = np.load(composite_dir / "composite_factor.npy", mmap_mode="r")
    dates = np.load(composite_dir / "dates.npy", allow_pickle=True)
    stocks = np.load(composite_dir / "stocks.npy", allow_pickle=True).astype(str)
    if composite.shape != (len(dates), len(stocks)):
        raise ValueError("合成因子形状与 dates/stocks 不一致")

    with np.load(DATA_PROCESSED / "panel.npz") as panel:
        if panel["close"].shape != composite.shape:
            raise ValueError("面板形状与合成因子不一致")
        eligible = panel["quote_valid"] & panel["ipo_eligible"]

    date_arr = pd.to_datetime(dates)
    bt_mask = (date_arr >= pd.Timestamp(args.start_date)) & (date_arr <= pd.Timestamp(args.end_date))
    bt_indices = np.where(bt_mask)[0]
    if not len(bt_indices):
        raise ValueError("回测区间没有交易日")
    T = len(dates)
    rebalance_indices = list(range(bt_indices[0], bt_indices[-1] - HOLDING_DAYS + 1, HOLDING_DAYS))
    if not rebalance_indices:
        raise ValueError("没有可回放的换仓日")

    period_indices = []
    for t in rebalance_indices:
        t1, t5 = t + 1, t + HOLDING_DAYS
        if t5 + 1 < T:
            period_indices.append((t, t1, t5))
    if not period_indices:
        raise ValueError("没有完整持仓周期")

    flags_path = args.flags_path.resolve()
    if not flags_path.is_file():
        raise FileNotFoundError(f"缺少 stock_flags 文件：{flags_path}")
    flags = pd.read_parquet(flags_path)
    flags["trade_date"] = pd.to_datetime(flags["trade_date"]).dt.strftime("%Y-%m-%d")
    needed_dates = {str(dates[t])[:10] for t, _, _ in period_indices}
    needed_dates |= {str(dates[t1])[:10] for _, t1, _ in period_indices}
    needed_dates |= {str(dates[t5 + 1])[:10] for _, _, t5 in period_indices}
    flags = flags[flags["trade_date"].isin(needed_dates)].copy()
    flags = flags.drop_duplicates(["trade_date", "ts_code"], keep="last")
    flags_by_date = {day: group for day, group in flags.groupby("trade_date")}
    limit_hit = (2, 3, 5, 6)

    def signal_tradable(day):
        group = flags_by_date.get(day)
        if group is None:
            return set()
        suspended = group["is_suspended"].fillna(1).astype(int) != 0
        is_st = group["is_st"].fillna(1).astype(int) != 0
        limit_status = pd.to_numeric(group["limit_status"], errors="coerce")
        hit = limit_status.isna() | limit_status.isin(limit_hit)
        return set(group.loc[~(suspended | is_st | hit), "ts_code"])

    schedules, targets = [], []
    period_id = 0
    selected_counts = []
    for t, t1, t5 in period_indices:
        signal_date = str(dates[t])[:10]
        eligible_t = eligible[t] & np.isin(stocks, list(signal_tradable(signal_date)))
        selected = select_top_n(np.asarray(composite[t]), args.candidate_n, eligible_t)
        if selected is None:
            print(f"{signal_date}: 过滤停牌/ST/涨跌停后有效候选不足 {args.candidate_n} 只，跳过", flush=True)
            continue
        period_id += 1
        selected_counts.append(len(selected))
        signal_date = str(dates[t])[:10]
        entry_date = str(dates[t1])[:10]
        exit_order_date = str(dates[t5])[:10]
        exit_date = str(dates[t5 + 1])[:10]
        schedules.append({
            "period_id": period_id, "signal_date": signal_date,
            "entry_date": entry_date, "exit_order_date": exit_order_date,
            "exit_date": exit_date, "target_count": args.top_n,
            "candidate_count": len(selected), "factor": "composite_zscore",
        })
        weight = 1.0 / args.top_n
        row = np.asarray(composite[t])
        for rank, index in enumerate(selected):
            local_symbol = str(stocks[index])
            targets.append({
                "period_id": period_id, "signal_date": signal_date,
                "entry_date": entry_date, "exit_date": exit_date,
                "local_symbol": local_symbol, "symbol": map_symbol(local_symbol),
                "factor": "composite_zscore", "factor_value": float(row[index]),
                "rank": rank + 1, "weight": weight,
            })
    if not schedules:
        raise ValueError("没有生成任何信号周期")

    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    calendar = [{"date": str(dates[i])[:10]}
                for i in range(rebalance_indices[0], rebalance_indices[-1] + HOLDING_DAYS + 2)
                if i < T]
    schedule_fields = ["period_id", "signal_date", "entry_date", "exit_order_date",
                       "exit_date", "target_count", "candidate_count", "factor"]
    target_fields = ["period_id", "signal_date", "entry_date", "exit_date",
                     "local_symbol", "symbol", "factor", "factor_value", "rank", "weight"]
    for path, fields, rows in (
            (output / "schedules.csv", schedule_fields, schedules),
            (output / "targets.csv", target_fields, targets),
            (output / "calendar.csv", ["date"], calendar)):
        temporary = path.with_name(path.name + ".tmp")
        with temporary.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(path)

    # Entry/exit flags are only for execution checks. Missing flags become
    # untradeable sentinels; signal-date selection never reads these future dates.
    flag_columns = ["date", "symbol", "is_suspended", "is_st", "limit_status",
                    "is_open_limit", "listed_trading_days"]
    flag_source = flags[["trade_date", "ts_code", "is_suspended", "is_st",
                         "limit_status", "is_open_limit", "listed_trading_days"]]
    entry_keys = pd.DataFrame([
        {"date": row["entry_date"], "symbol": row["symbol"],
         "local_symbol": row["local_symbol"]}
        for row in targets
    ])
    symbol_map = {row["local_symbol"]: row["symbol"] for row in targets}
    # The backtest submits exit orders on exit_order_date (T+5 close), while
    # exit_date is the following open. Flags must match the order date.
    exit_dates = sorted({row["exit_order_date"] for row in schedules})
    exit_symbols = sorted(symbol_map)
    exit_keys = pd.DataFrame([
        {"date": day, "symbol": symbol_map[local_symbol], "local_symbol": local_symbol}
        for day in exit_dates
        for local_symbol in exit_symbols
    ])
    flag_counts = {}
    for phase, keys in (("entry", entry_keys), ("exit", exit_keys)):
        merged = keys.merge(flag_source, left_on=["date", "local_symbol"],
                            right_on=["trade_date", "ts_code"], how="left")
        merged["is_suspended"] = merged["is_suspended"].fillna(1).astype(int)
        merged["is_st"] = merged["is_st"].fillna(1).astype(int)
        merged["is_open_limit"] = merged["is_open_limit"].fillna(1).astype(int)
        merged["limit_status"] = merged["limit_status"].fillna(9).astype(int)
        merged["listed_trading_days"] = merged["listed_trading_days"].fillna(-1).astype(int)
        flags_path_out = output / f"{phase}_flags.csv"
        temporary = flags_path_out.with_name(flags_path_out.name + ".tmp")
        with temporary.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=flag_columns)
            writer.writeheader()
            writer.writerows(merged[flag_columns].to_dict("records"))
        temporary.replace(flags_path_out)
        flag_counts[phase] = len(merged)

    factor_usage = {"composite_zscore": len(schedules)}
    manifest = {
        "schema_version": 1,
        "created_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "factor": "composite_zscore",
        "composite_dir": str(composite_dir),
        "composite_sha256": sha256_file(composite_dir / "composite_factor.npy"),
        "selection_sha256": (sha256_file(composite_dir / "selection.json")
                             if (composite_dir / "selection.json").is_file() else None),
        "holding_period_days": HOLDING_DAYS,
        "rebalance_days": HOLDING_DAYS,
        "top_n": args.top_n,
        "candidate_n": args.candidate_n,
        "frequency": "1d",
        "execution": "next_open_to_close",
        "requested_start_date": args.start_date,
        "requested_end_date": args.end_date,
        "first_signal_date": schedules[0]["signal_date"],
        "first_entry_date": schedules[0]["entry_date"],
        "last_signal_date": schedules[-1]["signal_date"],
        "last_exit_date": schedules[-1]["exit_date"],
        "period_count": len(schedules),
        "target_row_count": len(targets),
        "calendar_row_count": len(calendar),
        "unique_target_symbols": len({row["symbol"] for row in targets}),
        "factor_usage": factor_usage,
        "exclude_exchanges": ["BJSE"],
        "flags": {
            "entry": {"file": "entry_flags.csv", "rows": flag_counts["entry"],
                      "sha256": sha256_file(output / "entry_flags.csv")},
            "exit": {"file": "exit_flags.csv", "rows": flag_counts["exit"],
                     "symbols": len(exit_symbols), "dates": len(exit_dates),
                     "sha256": sha256_file(output / "exit_flags.csv")},
        },
        "rules": {
            "selection": "每个换仓日按合成因子值从高到低选候选，回测取前 top_n 只有效报价股票",
            "direction": "合成因子已按各分量训练期IC方向对齐，高值优先",
            "signal_filter": "信号日剔除ST、停牌、收盘涨停/跌停(limit_status 2/3/5/6)、缺失flags",
            "entry_execution": "入场日剔除ST、停牌、开盘涨停/跌停(is_open_limit)",
            "exit_execution": "退出日停牌/跌停(limit_status 5/6)不卖，保留残仓",
            "weights": f"每只目标权重1/{args.top_n}",
            "calendar": "信号t，t+1开盘买；t+5收盘后调仓；t+6开盘退出/换仓",
        },
        "files": {name: {"sha256": sha256_file(output / name), "rows": count}
                  for name, count in (("schedules.csv", len(schedules)),
                                      ("targets.csv", len(targets)),
                                      ("calendar.csv", len(calendar)))},
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"合成因子信号已保存: {output}", flush=True)
    print(f"  周期: {len(schedules)}，每期目标 {args.top_n}，候选 {args.candidate_n}", flush=True)
    print(f"  targets: {len(targets)} 行，calendar: {len(calendar)} 天", flush=True)


if __name__ == "__main__":
    main()
