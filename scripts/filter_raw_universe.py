# coding=utf-8
"""Filter excluded exchanges from raw stock Parquet, preserving all retained values."""

import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import sys
from uuid import uuid4

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from config.settings import DATA_RAW, EXCLUDED_STOCK_EXCHANGES

BATCH_SIZE = 131_072


def keep_rows(table, excluded):
    codes = table.column("ts_code")
    if codes.null_count:
        raise ValueError("ts_code contains nulls")
    valid = pc.match_substring_regex(codes, r"^[0-9]{6}\.(SH|SZ|BJ)$")
    if not pc.all(valid).as_py():
        raise ValueError("Unrecognized stock code or exchange in raw data")
    keep = pa.array([True] * table.num_rows)
    for exchange in excluded:
        keep = pc.and_(keep, pc.invert(pc.ends_with(codes, "." + exchange)))
    return table.filter(keep)


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def scan(path, excluded):
    source = pq.ParquetFile(path)
    if not {"ts_code", "trade_date", "open", "high", "low", "close", "vol"}.issubset(source.schema_arrow.names):
        raise ValueError(f"Missing OHLCV fields in {path.name}")
    counts, stocks, removed = Counter(), set(), set()
    first = last = None
    for batch in source.iter_batches(batch_size=BATCH_SIZE, columns=["ts_code", "trade_date"]):
        table = pa.Table.from_batches([batch])
        retained = keep_rows(table, excluded)
        code_counts = pc.value_counts(table.column("ts_code")).to_pylist()
        for row in code_counts:
            code = row["values"]
            counts[code.rsplit(".", 1)[1]] += row["counts"]
            stocks.add(code)
            if code.rsplit(".", 1)[1] in excluded:
                removed.add(code)
        bounds = pc.min_max(retained.column("trade_date")).as_py()
        if bounds["min"] is not None:
            first = bounds["min"] if first is None else min(first, bounds["min"])
            last = bounds["max"] if last is None else max(last, bounds["max"])
    source.close()
    return {"rows": sum(counts.values()), "rows_by_exchange": dict(sorted(counts.items())),
            "stock_count": len(stocks), "stock_counts_by_exchange": dict(Counter(s.rsplit(".", 1)[1] for s in stocks)),
            "removed_stocks": sorted(removed), "removed_rows": sum(counts[e] for e in excluded),
            "retained_date_start": str(first), "retained_date_end": str(last)}


def prepare(path, excluded, destination):
    before_stat = path.stat()
    before = scan(path, excluded)
    print(f"{path.name}: rows={before['rows']}, removed={before['removed_rows']}, "
          f"stocks_removed={len(before['removed_stocks'])}", flush=True)
    if before["removed_rows"] == 0:
        return {"path": str(path), "status": "already_filtered", "before": before}
    before_hash = digest(path)
    source = pq.ParquetFile(path)
    schema = source.schema_arrow
    metadata = dict(schema.metadata or {})
    if b"pandas" in metadata:
        pandas = json.loads(metadata[b"pandas"])
        for index in pandas.get("index_columns", []):
            if isinstance(index, dict) and index.get("kind") == "range":
                index["start"], index["stop"], index["step"] = 0, before["rows"] - before["removed_rows"], 1
        metadata[b"pandas"] = json.dumps(pandas).encode("utf-8")
    schema = schema.with_metadata(metadata)
    codec = source.metadata.row_group(0).column(0).compression.lower()
    if codec == "uncompressed":
        codec = None
    with pq.ParquetWriter(destination, schema, compression=codec) as writer:
        for number, batch in enumerate(source.iter_batches(batch_size=BATCH_SIZE), 1):
            retained = keep_rows(pa.Table.from_batches([batch]), excluded)
            if retained.num_rows:
                writer.write_table(retained.replace_schema_metadata(metadata), row_group_size=retained.num_rows)
            if number % 20 == 0:
                print(f"  {path.name}: wrote {number} source batches", flush=True)
    source.close()

    # Each retained batch is written as one row group. Compare every field value
    # and row order against a second, independent read of the original file.
    source, result = pq.ParquetFile(path), pq.ParquetFile(destination)
    if not source.schema_arrow.equals(result.schema_arrow, check_metadata=False):
        raise ValueError(f"Schema changed for {path.name}")
    group = kept_rows = 0
    for batch in source.iter_batches(batch_size=BATCH_SIZE):
        expected = keep_rows(pa.Table.from_batches([batch]), excluded)
        if not expected.num_rows:
            continue
        actual = result.read_row_group(group)
        if not expected.equals(actual, check_metadata=False):
            raise ValueError(f"Retained rows differ in {path.name}, group {group}")
        kept_rows += actual.num_rows
        group += 1
    if group != result.num_row_groups or kept_rows != before["rows"] - before["removed_rows"]:
        raise ValueError(f"Row count changed unexpectedly for {path.name}")
    source.close()
    result.close()
    after = scan(destination, excluded)
    if after["removed_rows"] or after["stock_count"] != before["stock_count"] - len(before["removed_stocks"]):
        raise ValueError(f"Unexpected stock universe for {path.name}")
    for exchange, count in before["rows_by_exchange"].items():
        if exchange not in excluded and after["rows_by_exchange"].get(exchange) != count:
            raise ValueError(f"Retained exchange row count changed for {exchange}")
    if (path.stat().st_size, path.stat().st_mtime_ns) != (before_stat.st_size, before_stat.st_mtime_ns):
        raise ValueError(f"Source changed during filtering: {path.name}")
    return {"path": str(path), "status": "verified", "before": before, "after": after,
            "before_sha256": before_hash, "after_sha256": digest(destination),
            "draft": str(destination), "source_size": before_stat.st_size,
            "source_mtime_ns": before_stat.st_mtime_ns,
            "all_retained_values_and_order_equal": True}


def apply_filters(paths, excluded, backup_root):
    backup = backup_root / ("raw_universe_" + datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid4().hex[:8])
    backup.mkdir(parents=True)
    report = {"status": "preparing", "excluded_exchanges": list(excluded), "files": []}
    report_path = backup / "manifest.json"

    def save():
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    save()
    installed = []
    try:
        for path in paths:
            draft = path.with_name(path.name + ".hs-" + uuid4().hex[:8] + ".tmp")
            row = prepare(path, excluded, draft)
            row["backup"] = str(backup / path.name)
            report["files"].append(row)
            save()
        for row in report["files"]:
            if row["status"] != "verified":
                continue
            path = Path(row["path"])
            if (path.stat().st_size, path.stat().st_mtime_ns) != (row["source_size"], row["source_mtime_ns"]):
                raise ValueError(f"Source changed before replacement: {path.name}")
            original = Path(row["backup"])
            if original.exists():
                raise ValueError("Backup already exists")
            os.replace(path, original)
            installed.append(row)
            os.replace(row["draft"], path)
            row["status"] = "installed"
            save()
        report["status"] = "complete"
        save()
    except Exception as error:
        for row in reversed(installed):
            original, path = Path(row["backup"]), Path(row["path"])
            if original.exists():
                if path.exists():
                    os.replace(path, backup / (path.name + ".filtered"))
                os.replace(original, path)
                row["status"] = "rolled_back"
        report["status"], report["error"] = "failed", str(error)
        save()
        raise
    print(f"Complete. Original files and verification manifest: {backup}", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="Verify, back up originals, then replace raw files")
    args = parser.parse_args()
    paths = [DATA_RAW / name for name in ("stock_daily.parquet", "stock_2026.parquet")
             if (DATA_RAW / name).is_file()]
    if not paths or not (DATA_RAW / "stock_daily.parquet").is_file():
        raise SystemExit("Missing raw stock_daily.parquet")
    root = PROJECT_ROOT.resolve()
    for path in paths:
        path.resolve().relative_to(root)
    excluded = tuple(EXCLUDED_STOCK_EXCHANGES)
    if excluded != ("BJ",):
        raise SystemExit("This cleanup expects EXCLUDED_STOCK_EXCHANGES=('BJ',)")
    if args.apply:
        backup_root = (root / "backups").resolve()
        backup_root.relative_to(root)
        apply_filters(paths, excluded, backup_root)
    else:
        for path in paths:
            print(json.dumps({"file": str(path), **scan(path, excluded)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
