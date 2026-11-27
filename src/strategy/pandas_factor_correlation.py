"""Pandas daily Spearman matrices and a resumable rolling correlation cache.

Raw factor values keep their signs.  Each day's full matrix is computed once
on the historical eligible stock cross section, using pairwise finite samples.
The selector consumes mean(abs(daily rho)), never abs(mean(daily rho)).

Only the strict upper triangle is saved for each day.  Committed day blobs
are immutable and SHA-256 verified.  Consecutive windows update compensated
sums and valid-day counts by subtracting departed days and adding entered
days.  Compensated accumulation avoids moving an exact threshold value below
that threshold through ordinary repeated-addition roundoff.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import socket
import uuid

import numpy as np
import pandas as pd

from . import rolling_factor_correlation as reference


_ALGORITHM = "pandas_daily_spearman_matrix_v1"
_HEX = re.compile(r"[0-9a-f]{64}")


def _compensated_add(total, compensation, values):
    """Update vector totals using Kahan summation, including negative deltas."""
    adjusted = values - compensation
    updated = total + adjusted
    compensation[:] = (updated - total) - adjusted
    total[:] = updated


def daily_spearman_matrix(values, eligible, min_stocks=20):
    """Return signed rho and joint-stock counts for a stock-by-factor panel.

    Infinite raw values must be replaced before calling pandas.  In pandas
    1.5, ranking a shared -inf before finite-pair deletion can otherwise change
    the answer.  Finite raw factor signs are never changed.  Average ties,
    per-pair re-ranking after missingness, constants and minimum observations
    follow DataFrame.corr(method='spearman').
    """
    minimum = reference._integer(min_stocks, "min_stocks", 2)
    values, eligible = np.asarray(values), np.asarray(eligible)
    if (values.ndim != 2 or values.shape[1] < 1 or values.dtype.kind not in "fiu"
            or eligible.shape != (values.shape[0],) or eligible.dtype != np.bool_
            or values.shape[0] > np.iinfo(np.int32).max):
        raise ValueError("values must be numeric stocks-by-factors with a matching boolean eligible mask")
    raw = np.asarray(values[eligible], dtype=np.float64)
    finite = np.isfinite(raw)
    clean = np.where(finite, raw, np.nan)
    observed = finite.astype(np.int32)
    nstocks = observed.T @ observed
    rho = pd.DataFrame(clean).corr(method="spearman", min_periods=minimum,
                                   numeric_only=True).to_numpy(dtype=np.float64, copy=True)
    if np.isinf(rho).any():
        raise RuntimeError("pandas returned an infinite Spearman coefficient")
    np.clip(rho, -1.0, 1.0, out=rho)
    rho[nstocks < minimum] = np.nan
    return rho, nstocks


class PandasDailyCorrelationCache:
    """Single-writer day-matrix cache; use as a context manager or call close.

    ``row_block_loader(names,start,end)`` optionally returns a lossless
    (days,stocks,factors) block.  With no block loader, each factor panel is
    requested separately from ``factor_loader``.  Neither path reads a date
    outside the requested block/window.  ``batch_days`` changes memory use,
    not scientific identity, so a resumed run can reduce its block size.
    """

    def __init__(self, folder, identity, factor_loader, eligible, *, factor_names,
                 min_stocks=20, batch_days=16, row_block_loader=None):
        if not isinstance(identity, dict) or not callable(factor_loader):
            raise ValueError("identity must be a dictionary and factor_loader must be callable")
        if row_block_loader is not None and not callable(row_block_loader):
            raise ValueError("row_block_loader must be callable")
        minimum = reference._integer(min_stocks, "min_stocks", 2)
        self.batch_days = reference._integer(batch_days, "batch_days")
        names = tuple(reference._name(name) for name in factor_names)
        if not names or len(set(names)) != len(names):
            raise ValueError("factor_names must be nonempty and unique")
        eligible = np.asarray(eligible)
        if (eligible.ndim != 2 or eligible.dtype != np.bool_
                or not all(eligible.shape) or eligible.shape[1] > np.iinfo(np.int32).max):
            raise ValueError("eligible must be a nonempty boolean date-by-stock matrix")
        self.factor_names = names
        self._factor_index = {name: index for index, name in enumerate(names)}
        self._triangle = np.triu_indices(len(names), k=1)
        self._pair_count = len(self._triangle[0])
        self._eligible = np.array(eligible, dtype=np.bool_, order="C", copy=True)
        self._shape = self._eligible.shape
        self._min_stocks = minimum
        self._factor_loader, self._row_block_loader = factor_loader, row_block_loader
        self._window, self._sum_abs, self._valid_days = None, None, None
        self._sum_compensation = None
        self.last_prepare = None
        self._closed, self._lock_stream, self._has_lock = True, None, False
        self.identity = {
            "schema_version": 1, "algorithm": _ALGORITHM,
            "algorithm_source_sha256": reference._digest(Path(__file__)),
            "shared_source_sha256": reference._digest(Path(reference.__file__)),
            "environment": {"numpy": np.__version__, "pandas": pd.__version__},
            "inputs": json.loads(reference._canonical(identity)),
            "shape": list(self._shape), "factor_names": list(names),
            "min_stocks": minimum,
            "eligible_sha256": hashlib.sha256(self._eligible.tobytes(order="C")).hexdigest(),
        }
        self.fingerprint = hashlib.sha256(reference._canonical(self.identity)).hexdigest()
        self.root = Path(folder) / self.fingerprint
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock_path = self.root / ".writer.lock"
        stream = self._lock_path.open("a+b")
        try:
            stream.seek(0, os.SEEK_END)
            if stream.tell() == 0:
                stream.write(b" ")
                stream.flush()
            reference._file_lock(stream, True)
        except OSError as exc:
            stream.close()
            raise RuntimeError(f"pandas correlation cache already has an active writer: {self._lock_path}") from exc
        self._lock_stream, self._has_lock, self._closed = stream, True, False
        self._lock_token = uuid.uuid4().hex
        try:
            stream.seek(1)
            stream.truncate(1)
            stream.write(reference._canonical({"token": self._lock_token, "pid": os.getpid(),
                                               "host": socket.gethostname()}))
            stream.flush()
            os.fsync(stream.fileno())
            expected = {"schema_version": 1, "fingerprint": self.fingerprint, "identity": self.identity}
            manifest = self.root / "manifest.json"
            if manifest.exists():
                if reference._json_read(manifest) != expected:
                    raise ValueError("pandas correlation cache identity or manifest is corrupt")
            else:
                others = [path for path in self.root.iterdir()
                          if path != self._lock_path and
                          re.fullmatch(r"manifest\.json\.pending_[0-9a-f]{32}", path.name) is None]
                if others:
                    raise ValueError("pandas correlation cache has files but no valid manifest")
                reference._json_write(manifest, expected)
            self._days = self.root / "days"
            self._days.mkdir(exist_ok=True)
        except BaseException:
            self.close()
            raise

    def __enter__(self):
        self._ensure_open()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def close(self):
        if getattr(self, "_closed", True):
            return
        self._closed = True
        stream = self._lock_stream
        try:
            if self._has_lock:
                reference._file_lock(stream, False)
        finally:
            self._has_lock = False
            stream.close()
            self._lock_stream = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def _ensure_open(self):
        if self._closed:
            raise RuntimeError("pandas correlation cache is closed")
        self._lock_stream.seek(1)
        try:
            owner = json.loads(self._lock_stream.read())
        except (ValueError, OSError) as exc:
            raise RuntimeError("pandas correlation cache writer lock metadata is corrupt") from exc
        if not isinstance(owner, dict) or owner.get("token") != self._lock_token:
            raise RuntimeError("pandas correlation cache writer lock was replaced")

    def _record_path(self, day):
        return self._days / f"{day:08d}.json"

    def _load_day(self, day):
        metadata = self._record_path(day)
        if not metadata.exists():
            return None
        record = reference._json_read(metadata)
        digest, filename = record.get("sha256", ""), record.get("data_file", "")
        key = f"{day:08d}"
        if (record.get("schema_version") != 1 or record.get("fingerprint") != self.fingerprint
                or record.get("day") != day or not isinstance(digest, str)
                or _HEX.fullmatch(digest) is None or filename != key + "_" + digest + ".npz"):
            raise ValueError("pandas correlation day commit record is corrupt")
        path = self._days / filename
        try:
            if path.stat().st_size != record.get("size_bytes") or reference._digest(path) != digest:
                raise ValueError("pandas correlation day SHA-256 mismatch")
            with np.load(path, allow_pickle=False) as packed:
                if set(packed.files) != {"rho", "nstocks"}:
                    raise ValueError("pandas correlation day arrays are invalid")
                rho, nstocks = packed["rho"], packed["nstocks"]
        except (OSError, EOFError) as exc:
            raise ValueError("pandas correlation day blob is missing or corrupt") from exc
        finite = np.isfinite(rho)
        if (rho.shape != (self._pair_count,) or rho.dtype != np.float64
                or nstocks.shape != (self._pair_count,) or nstocks.dtype != np.int32
                or np.isinf(rho).any() or np.any(np.abs(rho[finite]) > 1)
                or np.any(nstocks < 0) or np.any(nstocks > self._shape[1])
                or np.any(nstocks[finite] < self._min_stocks)):
            raise ValueError("pandas correlation day shape, dtype or content is corrupt")
        return rho, nstocks

    def _save_day(self, day, rho, nstocks):
        key = f"{day:08d}"
        temporary = self._days / (key + ".pending_" + uuid.uuid4().hex + ".npz")
        try:
            with temporary.open("xb") as stream:
                np.savez_compressed(stream, rho=rho, nstocks=nstocks)
                stream.flush()
                os.fsync(stream.fileno())
            digest = reference._digest(temporary)
            destination = self._days / (key + "_" + digest + ".npz")
            temporary.replace(destination)
            reference._json_write(self._record_path(day), {
                "schema_version": 1, "fingerprint": self.fingerprint, "day": day,
                "data_file": destination.name, "sha256": digest,
                "size_bytes": destination.stat().st_size,
            })
        finally:
            if temporary.exists():
                temporary.unlink()

    def _load_block(self, start, end):
        wanted = (end - start, self._shape[1], len(self.factor_names))
        if self._row_block_loader is not None:
            block = np.asarray(self._row_block_loader(list(self.factor_names), start, end))
            if block.shape != wanted or block.dtype.kind not in "fiu":
                raise ValueError("row block loader returned an incompatible shape or dtype")
            return np.asarray(block, dtype=np.float64)
        block = np.empty(wanted, dtype=np.float64)
        for j, name in enumerate(self.factor_names):
            panel = np.asarray(self._factor_loader(name))
            if panel.shape != self._shape or panel.dtype.kind not in "fiu":
                raise ValueError("factor loader returned an incompatible shape or dtype")
            block[:, :, j] = panel[start:end]
        return block

    def _bounds(self, start, end, min_days):
        start = reference._integer(start, "start", 0)
        end = reference._integer(end, "end", 1)
        min_days = reference._integer(min_days, "min_days")
        if not 0 <= start < end <= self._shape[0]:
            raise ValueError("correlation window must be a nonempty in-range half-open interval")
        return start, end, min_days

    def prepare_window(self, start, end, *, min_days=1000, progress=None):
        """Prepare all pairs once; update an overlapping window with daily deltas.

        Statistics are committed to this instance only after the full window
        succeeds.  Newly finished daily blobs remain reusable after failure.
        Existing overlap already represented in memory is not reread per pair.
        """
        self._ensure_open()
        start, end, _ = self._bounds(start, end, min_days)
        if progress is not None and not callable(progress):
            raise ValueError("progress must be callable")
        total, computed, prepared = end - start, 0, 0
        if self._window is not None:
            old_start, old_end = self._window
            overlap_start, overlap_end = max(old_start, start), min(old_end, end)
        else:
            overlap_start = overlap_end = 0
        if overlap_start < overlap_end:
            sums, counts = self._sum_abs.copy(), self._valid_days.copy()
            compensation = self._sum_compensation.copy()
            for a, b in ((old_start, overlap_start), (overlap_end, old_end)):
                for day in range(a, b):
                    stored = self._load_day(day)
                    if stored is None:
                        raise ValueError("a previously prepared pandas correlation day is missing")
                    rho, _ = stored
                    finite = np.isfinite(rho)
                    _compensated_add(sums, compensation, -np.where(finite, np.abs(rho), 0.0))
                    counts -= finite
                    empty = counts == 0
                    sums[empty], compensation[empty] = 0.0, 0.0
            intervals = [(start, overlap_start), (overlap_end, end)]
            prepared = overlap_end - overlap_start
        else:
            sums = np.zeros(self._pair_count, dtype=np.float64)
            compensation = np.zeros(self._pair_count, dtype=np.float64)
            counts = np.zeros(self._pair_count, dtype=np.int32)
            intervals = [(start, end)]

        def report():
            state = {"prepared_days": prepared, "total_days": total,
                     "computed_days": computed, "reused_days": prepared - computed}
            if progress is not None:
                progress(state)
            return state

        for a, b in intervals:
            for block_start in range(a, b, self.batch_days):
                block_end = min(b, block_start + self.batch_days)
                missing = [day for day in range(block_start, block_end)
                           if not self._record_path(day).exists()]
                block = self._load_block(block_start, block_end) if missing else None
                for day in range(block_start, block_end):
                    stored = self._load_day(day)
                    if stored is None:
                        full_rho, full_counts = daily_spearman_matrix(
                            block[day - block_start], self._eligible[day], self._min_stocks)
                        rho = np.ascontiguousarray(full_rho[self._triangle], dtype=np.float64)
                        nstocks = np.ascontiguousarray(full_counts[self._triangle], dtype=np.int32)
                        self._save_day(day, rho, nstocks)
                        computed += 1
                    else:
                        rho, _ = stored
                    finite = np.isfinite(rho)
                    _compensated_add(sums, compensation, np.where(finite, np.abs(rho), 0.0))
                    counts += finite
                    prepared += 1
                    report()
                del block
        tolerance = 64 * np.finfo(np.float64).eps * max(1, total)
        if (prepared != total or np.any(counts < 0) or np.any(counts > total)
                or not np.isfinite(sums).all() or np.any(sums < -tolerance)
                or np.any(sums > counts + tolerance)):
            raise RuntimeError("rolling pandas correlation aggregates are inconsistent")
        np.maximum(sums, 0.0, out=sums)
        sums[counts == 0] = 0.0
        compensation[counts == 0] = 0.0
        self._window, self._sum_abs, self._valid_days = (start, end), sums, counts
        self._sum_compensation = compensation
        self.last_prepare = report()
        return dict(self.last_prepare)

    def mean_abs(self, a, b, start, end, *, min_days=1000):
        """Read a prepared pair in O(1), preparing its daily window if needed."""
        self._ensure_open()
        a, b = reference._name(a), reference._name(b)
        if a == b:
            raise ValueError("a correlation pair must contain two different factors")
        if a not in self._factor_index or b not in self._factor_index:
            raise ValueError("correlation factor does not belong to the cached factor order")
        start, end, min_days = self._bounds(start, end, min_days)
        newly_computed = 0
        if self._window != (start, end):
            newly_computed = self.prepare_window(start, end, min_days=min_days)["computed_days"]
        i, j = sorted((self._factor_index[a], self._factor_index[b]))
        index = i * len(self.factor_names) - i * (i + 1) // 2 + j - i - 1
        count = int(self._valid_days[index])
        value = float(np.clip(self._sum_abs[index] / count, 0.0, 1.0)) if count >= min_days else float("nan")
        return {"mean_abs": value, "valid_days": count, "total_days": end - start,
                "newly_computed_days": newly_computed}
