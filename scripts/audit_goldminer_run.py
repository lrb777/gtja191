# coding=utf-8
"""离线审计掘金回测运行目录：成交价是否为下一开盘、现金是否被成交解释。

用法：
    python scripts/audit_goldminer_run.py <run_dir>

价格审计使用 data/raw/stock_daily.parquet 的原始未复权 open/close，不需要掘金终端。
现金对账复用对应 goldminer_* 目录 strategy_core.audit_cash_flows，写入
cash_reconciliation.csv 与 cash_audit.json。
"""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = PROJECT_ROOT / "data" / "raw"


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def local_to_ts_code(symbol):
    exchange, code = str(symbol).split(".")
    suffix = {"SHSE": "SH", "SZSE": "SZ", "BJSE": "BJ"}[exchange]
    return f"{code}.{suffix}"


def load_raw_prices(symbols, start, end):
    try:
        import pyarrow.parquet as pq
    except ImportError as error:
        raise SystemExit("需要 pyarrow 读取原始 parquet；请先安装 pyarrow") from error
    source = DATA_RAW / "stock_daily.parquet"
    if not source.exists():
        raise SystemExit(f"找不到原始行情：{source}")
    start_dt = datetime.fromisoformat(start)
    end_dt = datetime.fromisoformat(end)
    prices = {}
    symbols = sorted(symbols)
    for offset in range(0, len(symbols), 400):
        chunk = symbols[offset:offset + 400]
        table = pq.read_table(
            source,
            columns=["ts_code", "trade_date", "open", "close"],
            filters=[("ts_code", "in", chunk),
                     ("trade_date", ">=", start_dt),
                     ("trade_date", "<=", end_dt)],
        )
        for row in table.to_pylist():
            day = row["trade_date"].strftime("%Y-%m-%d")
            prices[(row["ts_code"], day)] = (float(row["open"]), float(row["close"]))
    return prices


def price_audit(run_dir):
    fills = read_csv(run_dir / "fills_raw.csv")
    needed = set()
    for fill in fills:
        ts_code = local_to_ts_code(fill["symbol"])
        signal_day = str(fill.get("submitted_at", ""))[:10]
        expected_day = str(fill.get("expected_execution_date", ""))[:10]
        if signal_day:
            needed.add((ts_code, signal_day))
        if expected_day:
            needed.add((ts_code, expected_day))
    if not needed:
        return {"total": 0, "note": "没有成交记录"}
    start = min(day for _, day in needed)
    end = max(day for _, day in needed)
    prices = load_raw_prices({symbol for symbol, _ in needed}, start, end)
    fields = ["fill_id", "order_id", "symbol", "submitted_at", "reported_at",
              "expected_execution_date", "side", "volume", "price", "next_open",
              "price_to_next_open", "matches_next_open", "signal_close",
              "price_to_signal_close", "matches_signal_close"]
    counts = Counter()
    stream = (run_dir / "execution_audit_offline.csv").open("w", encoding="utf-8-sig", newline="")
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    try:
        for fill in fills:
            ts_code = local_to_ts_code(fill["symbol"])
            signal_day = str(fill.get("submitted_at", ""))[:10]
            expected_day = str(fill.get("expected_execution_date", ""))[:10]
            price = float(fill["price"])
            next_open = prices.get((ts_code, expected_day), (None, None))[0]
            signal_close = prices.get((ts_code, signal_day), (None, None))[1]
            open_ratio = price / next_open if next_open else None
            close_ratio = price / signal_close if signal_close else None
            match_open = open_ratio is not None and 0.998 <= open_ratio <= 1.002
            match_close = close_ratio is not None and 0.998 <= close_ratio <= 1.002
            if match_open:
                counts["next_open"] += 1
                if abs(open_ratio - 1) <= 1e-6:
                    counts["next_open_exact"] += 1
                else:
                    counts["next_open_slippage"] += 1
            elif match_close:
                counts["signal_close"] += 1
            else:
                counts["neither"] += 1
            counts["total"] += 1
            row = {"fill_id": fill.get("fill_id", ""), "order_id": fill.get("order_id", ""),
                   "symbol": fill["symbol"], "submitted_at": fill.get("submitted_at", ""),
                   "reported_at": fill.get("reported_at", ""),
                   "expected_execution_date": expected_day, "side": fill.get("side", ""),
                   "volume": fill.get("volume", ""), "price": price,
                   "next_open": next_open, "price_to_next_open": open_ratio,
                   "matches_next_open": int(match_open), "signal_close": signal_close,
                   "price_to_signal_close": close_ratio, "matches_signal_close": int(match_close)}
            writer.writerow(row)
    finally:
        stream.close()
    summary = {
        "total": counts["total"],
        "matches_next_open": counts["next_open"],
        "next_open_exact": counts["next_open_exact"],
        "next_open_with_slippage": counts["next_open_slippage"],
        "matches_signal_close_only": counts["signal_close"],
        "neither_next_open_nor_signal_close": counts["neither"],
        "rules": {
            "price_source": "data/raw/stock_daily.parquet 原始未复权 open/close",
            "match": "成交价/下一交易日开盘价落在[0.998,1.002]视为下一开盘成交（含0.1%滑点）",
            "signal_close": "成交价/信号日收盘价落在[0.998,1.002]视为当日收盘成交",
        },
        "path": str(run_dir / "execution_audit_offline.csv"),
    }
    (run_dir / "execution_audit_offline.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def cash_audit(run_dir):
    factor_name = run_dir.parent.parent.name
    factor_dir = PROJECT_ROOT / "archive" / "backtests" / factor_name
    sys.path.insert(0, str(factor_dir))
    try:
        from strategy_core import audit_cash_flows
    except ImportError as error:
        return {"error": f"无法导入 {factor_dir / 'strategy_core.py'}：{error}"}
    try:
        return audit_cash_flows(run_dir)
    except Exception as error:
        return {"error": f"{type(error).__name__}: {error}"}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) != 1:
        raise SystemExit("用法：python scripts/audit_goldminer_run.py <run_dir>")
    run_dir = Path(argv[0]).resolve()
    if not run_dir.is_dir():
        raise SystemExit(f"运行目录不存在：{run_dir}")
    print("价格审计...", flush=True)
    price = price_audit(run_dir)
    print(json.dumps(price, ensure_ascii=False, indent=2))
    print("\n现金对账...", flush=True)
    cash = cash_audit(run_dir)
    print(json.dumps(cash, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
