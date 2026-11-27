# coding=utf-8
"""从 DolphinDB 导出 stock_flags 到 data/raw/stock_flags.parquet（仅沪深）。"""
import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from config.settings import DATA_RAW, EXCLUDED_STOCK_EXCHANGES
from src.data.ddb_client import DDBClient


def main():
    parser = argparse.ArgumentParser(description="导出 stock_flags")
    parser.add_argument("--start", default="2014-01-01")
    parser.add_argument("--end", default="2026-08-31")
    parser.add_argument("--output", type=Path, default=DATA_RAW / "stock_flags.parquet")
    args = parser.parse_args()

    with DDBClient() as client:
        flags = client.get_stock_flags(args.start, args.end)

    excluded_suffixes = tuple("." + exchange for exchange in EXCLUDED_STOCK_EXCHANGES)
    if excluded_suffixes:
        flags = flags.loc[~flags["ts_code"].str.endswith(excluded_suffixes, na=False)].copy()
    flags = flags.drop_duplicates(["trade_date", "ts_code"], keep="last")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    flags.to_parquet(args.output, index=False)
    print(f"stock_flags 已保存: {args.output}")
    print(f"  行数: {len(flags)}")
    print(f"  股票: {flags['ts_code'].nunique()}")
    print(f"  日期: {flags['trade_date'].min().date()} ~ {flags['trade_date'].max().date()}")
    print(f"  交易所: {flags['ts_code'].str.rsplit('.', n=1).str[-1].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
